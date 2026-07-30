import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =====================
# Device
# =====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# =====================
# Dataset
# =====================

transform = transforms.ToTensor()


train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)


test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)


test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


# =====================
# LeNet-5
# =====================

class LeNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            1,
            6,
            kernel_size=5
        )

        self.pool1 = nn.AvgPool2d(
            kernel_size=2,
            stride=2
        )


        self.conv2 = nn.Conv2d(
            6,
            16,
            kernel_size=5
        )

        self.pool2 = nn.AvgPool2d(
            kernel_size=2,
            stride=2
        )


        self.flatten = nn.Flatten()


        self.fc1 = nn.Linear(
            256,
            120
        )


        self.fc2 = nn.Linear(
            120,
            84
        )


        self.fc3 = nn.Linear(
            84,
            10
        )


        self.activation = nn.Tanh()



    def forward(self, x):

        x = self.conv1(x)
        x = self.activation(x)
        x = self.pool1(x)


        x = self.conv2(x)
        x = self.activation(x)
        x = self.pool2(x)


        x = self.flatten(x)


        x = self.fc1(x)
        x = self.activation(x)


        x = self.fc2(x)
        x = self.activation(x)


        x = self.fc3(x)


        return x



# =====================
# Model
# =====================

model = LeNet().to(device)


# Loss

criterion = nn.CrossEntropyLoss()


# Optimizer

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)



# =====================
# Training
# =====================

epochs = 5


for epoch in range(epochs):

    model.train()

    total_loss = 0


    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)


        # Forward

        outputs = model(images)


        # Loss

        loss = criterion(outputs, labels)


        # Clear gradients

        optimizer.zero_grad()


        # Backpropagation

        loss.backward()


        # Update weights

        optimizer.step()


        total_loss += loss.item()



    print(
        f"Epoch {epoch+1}/{epochs}  Loss: {total_loss:.4f}"
    )



# =====================
# Testing
# =====================

model.eval()


correct = 0
total = 0


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)


        outputs = model(images)


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        total += labels.size(0)

        correct += (predictions == labels).sum().item()



accuracy = 100 * correct / total


print(
    f"Test Accuracy: {accuracy:.2f}%"
)