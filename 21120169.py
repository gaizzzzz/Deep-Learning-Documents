#Import Necessary Libraries

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Load MNIST dataset

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

train_dataset = torchvision.datasets.MNIST(root = './data', train = True, download = True, transform = transform)
test_dataset = torchvision.datasets.MNIST(root = './data', train = False, download = True, transform = transform)

train_loader = DataLoader(train_dataset, batch_size = 64, shuffle = True)
test_loader = DataLoader(test_dataset, batch_size = 1000, shuffle = True)

# Build CNN

class CNN(nn.Module):
  def __init__(self):
    super(CNN, self).__init__()
    # CV_1 layer
    self.conv1 = nn.Conv2d(in_channels = 1, out_channels = 50, kernel_size = 5, padding = 0)
    self.pool = nn.MaxPool2d(kernel_size = 2, stride = 2)

    # CV_2 layer
    self.conv2 = nn.Conv2d(in_channels = 50, out_channels = 40, kernel_size = 5, padding = 0)

    # FC layer
    self.fc_3 = nn.Linear(40 * 4 * 4, 128)
    self.fc_4 = nn.Linear(128, 10)

  def forward(self, x):
    x = self.pool(torch.relu(self.conv1(x))) # Conv1 + ReLU + MaxPooling
    x = self.pool(torch.relu(self.conv2(x))) # Conv2 + ReLU + MaxPooling
    x = x.view(-1, 40 * 4 * 4)               # Flatten
    x = torch.relu(self.fc_3(x))             # FC + ReLU
    x = self.fc_4(x)                         # output

    return x

# Model Initialization, Loss Function and Optimizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.01)

# Training Model

num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # Forward + backward + optimize
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f'Epoch [{epoch + 1}/{num_epochs}]: Loss = {running_loss / len(train_loader):.4f}')

#Evaluation

model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy on Test dataset: {100 * correct / total:.2f}%')

