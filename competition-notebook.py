#!/usr/bin/env python
# coding: utf-8

# # Necessary Libraries

# In[1]:


get_ipython().run_cell_magic('capture', '', '!pip install transformers peft accelerate \\\n    -U --no-index --find-links /kaggle/input/lmsys-wheel-files\n!pip install --no-index /kaggle/input/bitsandbytes0-42-0/bitsandbytes-0.42.0-py3-none-any.whl --find-links=/kaggle/input/bitsandbytes0-42-0\n#can install triton truoc autoawq\n!pip install --no-index /kaggle/input/eedi-library-2/triton-3.1.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl\n!pip install --no-index /kaggle/input/eedi-library-2/autoawq-0.2.7.post2-py3-none-any.whl\n')


# In[2]:


import os, math, numpy as np
import sys
from transformers import AutoTokenizer, AutoModel
import pandas as pd
from tqdm import tqdm
import re, gc
import torch
import torch.nn.functional as F
from torch import Tensor
import peft
from torch.utils.data import DataLoader, Dataset
pd.set_option('display.max_rows', 300)


# # Configuration

# In[3]:


# model paths
QW25_MODEL = "/kaggle/input/qwen2.5/transformers/32b-instruct-awq/1"
LORA_MODEL = '/kaggle/input/2211-lora-14b/transformers/default/1'
QW14B_MODEL = "/kaggle/input/qw14b-awq/transformers/default/1"

# dataset paths
TRAIN_SET = "/kaggle/input/eedi-mining-misconceptions-in-mathematics/train.csv"
TEST_SET = "/kaggle/input/eedi-mining-misconceptions-in-mathematics/test.csv"
MISCONCEPTION_MAP_SET = "/kaggle/input/eedi-mining-misconceptions-in-mathematics/misconception_mapping.csv"

# submission flag
IS_SUBMISSION = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
IS_SUBMISSION = True

# parameters
MAX_LENGTH = 512
LOAD_IN_4BIT = False
BATCH_SIZE = 16
QUERY_MAX_LEN = 320
DOC_MAX_LEN = 48


# # Load Data

# In[4]:


df_train = pd.read_csv(TRAIN_SET).fillna(-1).sample(10, random_state = 42).reset_index(drop = True)
df_test = pd.read_csv(TEST_SET)
df_misconception_mapping = pd.read_csv(MISCONCEPTION_MAP_SET)


# ## Check if Notebook is Submitted

# In[5]:


if not IS_SUBMISSION:
    df_ret = df_train.copy()
else:
    df_ret = df_test.copy()


# # Preprocessing

# ## Format Input

# In[6]:


TEMPLATE_INPUT_V3 = '{QUESTION}\nCorrect answer: {CORRECT_ANSWER}\nStudent wrong answer: {STUDENT_WRONG_ANSWER}'
def format_input_v3(row, wrong_choice):
    assert wrong_choice in "ABCD"
    question_text = row["QuestionText"]
    subject_name = row["SubjectName"]
    construct_name = row["ConstructName"]
    correct_answer = row["CorrectAnswer"]
    assert wrong_choice != correct_answer
    correct_answer_text = row[f"Answer{correct_answer}Text"]
    wrong_answer_text = row[f"Answer{wrong_choice}Text"]
    formatted_question = f"Question: {question_text}\nSubjectName: {subject_name}\nConstructName: {construct_name}"

    return {
        "QUESTION": formatted_question,
        "CORRECT_ANSWER": correct_answer_text,
        "STUDENT_WRONG_ANSWER": wrong_answer_text,
        "MISCONCEPTION_ID": row.get(f'Misconception{wrong_choice}Id'),
        "PROMPT": TEMPLATE_INPUT_V3.format(
            QUESTION = formatted_question, 
            CORRECT_ANSWER = correct_answer_text, 
            STUDENT_WRONG_ANSWER = wrong_answer_text
        )
    }
items = []
target_ids = []
for _, row in df_ret.iterrows():
    for choice in "ABCD":
        if choice == row["CorrectAnswer"]:
            continue
        if not IS_SUBMISSION and row[f'Misconception{choice}Id'] == -1:
            continue
        item = {
            "QuestionId_Answer": f'{row["QuestionId"]}_{choice}',  
            "Prompt": format_input_v3(row, choice)["PROMPT"]  
        }
        items.append(item)
        misconception_id = row.get(f'Misconception{choice}Id', -1)
        target_ids.append(int(misconception_id))

df_input = pd.DataFrame(items)


# ## Prompt Engineering

# In[7]:


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'<instruct>{task_description}\n<query>{query}'

def get_detailed_example(task_description: str, query: str, response: str) -> str:
    return f'<instruct>{task_description}\n<query>{query}\n<response>{response}'

def get_new_queries(queries, query_max_len, examples_prefix, tokenizer):
    inputs = tokenizer(
        queries,
        max_length = query_max_len - len(tokenizer('<s>', add_special_tokens = False)['input_ids']) 
            - len(tokenizer('\n<response></s>', add_special_tokens = False)['input_ids']),
        return_token_type_ids = False,
        truncation = True,
        return_tensors = None,
        add_special_tokens = False
    )
    prefix_ids = tokenizer(examples_prefix, add_special_tokens = False)['input_ids']
    suffix_ids = tokenizer('\n<response>', add_special_tokens = False)['input_ids']
    new_max_length = (len(prefix_ids) + len(suffix_ids) + query_max_len + 8) // 8 * 8 + 8
    new_queries = tokenizer.batch_decode(inputs['input_ids'])
    
    for i in range(len(new_queries)):
        new_queries[i] = examples_prefix + new_queries[i] + '\n<response>'
        
    return new_max_length, new_queries

task =  "Given a math problem with correct and incorrect answers, identify the misconception behind the student's incorrect choice."
queries = [
    get_detailed_instruct(task, q) for q in df_input['Prompt']
]
documents = df_misconception_mapping['MisconceptionName'].tolist()

tokenizer = AutoTokenizer.from_pretrained(LORA_MODEL)
examples_prefix = ''
new_query_max_len, new_queries = get_new_queries(queries, QUERY_MAX_LEN, examples_prefix, tokenizer)

data = {'texts': new_queries + documents}


# ## Embedding

# In[8]:


folds = [[0, 5], [1, 5], [2, 5], [3, 5], [4, 5]]

def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim = 1) - 1
        batch_size = last_hidden_states.shape[0]
        
        return last_hidden_states[
            torch.arange(batch_size, device = last_hidden_states.device), sequence_lengths
        ]

def get_embeddings_in_batches(model, tokenizer, texts, max_length, batch_size = 16):
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc = "Embedding"):
        batch_texts = texts[i : i + batch_size]
        batch_dict = tokenizer(
            batch_texts,
            max_length = max_length,
            padding = True,
            truncation = True,
            return_tensors = "pt",
        ).to("cuda")
        
        with torch.no_grad(), torch.amp.autocast("cuda"):
            outputs = model(**batch_dict)
            batch_embeddings = last_token_pool(
                outputs.last_hidden_state, batch_dict["attention_mask"]
            )
            batch_embeddings = F.normalize(batch_embeddings, p = 2, dim = 1).cpu()
        embeddings.append(batch_embeddings)
        
    return torch.cat(embeddings, dim = 0)

def load_model_and_tokenizer(base_model_path, lora_path, load_in_4bit = False):
    model = AutoModel.from_pretrained(
        base_model_path,
        device_map = 0,
        torch_dtype = torch.float16,
        load_in_4bit= load_in_4bit,  
    )
    tokenizer = AutoTokenizer.from_pretrained(
        lora_path if lora_path else base_model_path
    )
    model.resize_token_embeddings(len(tokenizer))
    if lora_path:
        model = peft.PeftModel.from_pretrained(model, lora_path)
        
    return model, tokenizer


# ## Model Building and Tokenizing

# In[9]:


model, tokenizer = load_model_and_tokenizer(
    QW14B_MODEL, LORA_MODEL, load_in_4bit = LOAD_IN_4BIT
)


# In[10]:


V_queries = get_embeddings_in_batches(model, tokenizer, new_queries, max_length = QUERY_MAX_LEN, batch_size = BATCH_SIZE)
V_documents = get_embeddings_in_batches(model, tokenizer, documents, max_length = DOC_MAX_LEN, batch_size = BATCH_SIZE)


# # Negative Mining (maybe)

# In[11]:


os.environ["TOKENIZERS_PARALLELISM"] = "false"

# using k-NN to find top-k nearest objects (indices)
from sklearn.neighbors import NearestNeighbors
neighbors_model = NearestNeighbors(n_neighbors = 25, 
                                   metric = 'cosine', 
                                   algorithm = "brute", 
                                   n_jobs = -1)
neighbors_model.fit(V_documents)
dists, indices = neighbors_model.kneighbors(V_queries)


# In[12]:


rows = []
for idx, row in df_ret.iterrows():
    for option in ["A", "B", "C", "D"]:
        if option == row.CorrectAnswer:
            continue
            
        correct_answer = row[f"Answer{row.CorrectAnswer}Text"]

        query_text =f"### SubjectName: {row['SubjectName']}\n### ConstructName: {row['ConstructName']}\n### Question: {row['QuestionText']}\n### Correct Answer: {correct_answer}\n### Misconcepte Incorrect answer: {option}.{row[f'Answer{option}Text']}"
        rows.append({"query_text": query_text, 
                     "QuestionId_Answer": f"{row.QuestionId}_{option}",
                     "ConstructName": row.ConstructName,
                     "SubjectName": row.SubjectName,
                     "QuestionText": row.QuestionText,
                     "correct_answer": correct_answer,
                     "incorrect_answer": row[f"Answer{option}Text"]
                     })

summarized_df = pd.DataFrame(rows)
summarized_df.head()


# ## Free Memory

# In[13]:


if "model" in globals():
    del model
if "tokenizer" in globals():
    del tokenizer
if "V_queries" in globals():
    del V_queries
if "V_documents" in globals():
    del V_documents

gc.collect()
torch.cuda.empty_cache()


# ## Save Data for Next Steps

# In[14]:


np.save("indices.npy", indices)
summarized_df.to_parquet("df.parquet", index = False)


# # Apply Logits Processor Zoo for VLLM

# In[15]:


get_ipython().run_cell_magic('time', '', '!pip uninstall -y torch\n!pip install -q --no-index --find-links=/kaggle/input/making-wheels-of-necessary-packages-for-vllm vllm\n!pip install -q -U /kaggle/input/vllm-t4-fix/grpcio-1.62.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl\n!pip install -q -U /kaggle/input/vllm-t4-fix/ray-2.11.0-cp310-cp310-manylinux2014_x86_64.whl\n!pip install -q --no-deps --no-index /kaggle/input/hf-libraries/sentence-transformers/sentence_transformers-3.1.0-py3-none-any.whl\n!pip install --no-deps --no-index /kaggle/input/logits-processor-zoo/logits_processor_zoo-0.1.0-py3-none-any.whl\n')


# In[16]:


get_ipython().run_cell_magic('writefile', 'run_vllm.py', '\nimport vllm\nimport numpy as np\nimport pandas as pd\nfrom transformers import PreTrainedTokenizer, AutoTokenizer\nfrom typing import List\nimport torch\nfrom logits_processor_zoo.vllm import MultipleChoiceLogitsProcessor\nimport re\n\nMISCONCEPTION_MAP_SET = "/kaggle/input/eedi-mining-misconceptions-in-mathematics/misconception_mapping.csv"\nQW25_MODEL = "/kaggle/input/qwen2.5/transformers/32b-instruct-awq/1"\ntokenizer = AutoTokenizer.from_pretrained(QW25_MODEL)\n\ndef preprocess_text(x):\n    x = re.sub("http\\w+", \'\',x)   # Delete URL\n    x = re.sub(r"\\.+", ".", x)    # Replace consecutive commas and periods with one comma and period character\n    x = re.sub(r"\\,+", ",", x)\n    x = re.sub(r"\\\\\\(", " ", x)\n    x = re.sub(r"\\\\\\)", " ", x)\n    x = re.sub(r"[ ]{1,}", " ", x)\n    x = x.strip()                 # Remove empty characters at the beginning and end\n    return x\n\nPROMPT = """Here is a question about {ConstructName}({SubjectName}).\nQuestion: {Question}\nCorrect Answer: {CorrectAnswer}\nIncorrect Answer: {IncorrectAnswer}\n\nYou are a Mathematics teacher. Your task is to reason and identify the misconception behind the Incorrect Answer with the Question.\nAnswer concisely what misconception it is to lead to getting the incorrect answer.\nPick the correct misconception number from the below:\n\n{Retrival}\n"""\n\ndef apply_template(row, tokenizer):\n    messages = [\n        {\n            "role": "user", \n            "content": preprocess_text(\n                PROMPT.format(\n                    ConstructName = row["ConstructName"],\n                    SubjectName = row["SubjectName"],\n                    Question = row["QuestionText"],\n                    IncorrectAnswer = row[f"incorrect_answer"],\n                    CorrectAnswer = row[f"correct_answer"],\n                    Retrival = row[f"retrieval"]\n                )\n            )\n        }\n    ]\n    text = tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)\n    return text\n\ndf_misconception_map = pd.read_csv(MISCONCEPTION_MAP_SET)\n\nsummarized_df = pd.read_parquet("df.parquet")\nindices = np.load("indices.npy")\n\ndef get_candidates(c_indices):\n    candidates = []\n\n    mis_names = df_misconception_map["MisconceptionName"].values\n    for ix in c_indices:\n        c_names = []\n        for i, name in enumerate(mis_names[ix]):\n            c_names.append(f"{i+1}. {name}")\n\n        candidates.append("\\n".join(c_names))\n        \n    return candidates\n\nllm = vllm.LLM(\n    QW25_MODEL,\n    quantization = "awq",\n    tensor_parallel_size = 2,\n    gpu_memory_utilization = 0.90, \n    trust_remote_code = True,\n    dtype = "half", \n    enforce_eager = True,\n    max_model_len = 5120,\n    disable_log_stats = True\n)\ntokenizer = llm.get_tokenizer()\n\nsurvivors = indices[:, -1:]\n\nfor i in range(3):\n    c_indices = np.concatenate([indices[:, -8*(i+1)-1:-8*i-1], survivors], axis = 1)\n    \n    summarized_df["retrieval"] = get_candidates(c_indices)\n    summarized_df["text"] = summarized_df.apply(lambda row: apply_template(row, tokenizer), axis = 1)\n    \n    print("Example:")\n    print(summarized_df["text"].values[0])\n    print()\n    \n    responses = llm.generate(\n        summarized_df["text"].values,\n        vllm.SamplingParams(\n            n = 1,  # Number of output sequences to return for each prompt.\n            top_k = 1,  # Float that controls the cumulative probability of the top tokens to consider.\n            temperature = 0,  # randomness of the sampling\n            seed = 777, # Seed for reprodicibility\n            skip_special_tokens = False,  # Whether to skip special tokens in the output.\n            max_tokens = 1,  # Maximum number of tokens to generate per output sequence.\n            logits_processors = [MultipleChoiceLogitsProcessor(tokenizer, \n                                                               choices = ["1", "2", "3", "4", "5", "6", "7", "8", "9"])]\n        ),\n        use_tqdm = True\n    )\n    \n    responses = [x.outputs[0].text for x in responses]\n    summarized_df["response"] = responses\n    \n    llm_choices = summarized_df["response"].astype(int).values - 1\n    \n    survivors = np.array([cix[best] for best, cix in zip(llm_choices, c_indices)]).reshape(-1, 1)\n\nresults = []\n\nfor i in range(indices.shape[0]):\n    ix = indices[i]\n    llm_choice = survivors[i, 0]\n    \n    results.append(" ".join([str(llm_choice)] + [str(x) for x in ix if x != llm_choice]))\n\n\nsummarized_df["MisconceptionId"] = results\nsummarized_df.to_csv("submission.csv", columns = ["QuestionId_Answer", "MisconceptionId"], index = False)\nsummarized_df\n')


# In[17]:


get_ipython().system('python run_vllm.py')


# In[18]:


pd.read_csv("submission.csv")

