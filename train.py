import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import DigitCNN

# Use GPU if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Make Every Picture Match (Preprocessing)
train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=train_transform)
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=test_transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

# 2. Initialize Model, Loss Function, and Optimizer
model = DigitCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

# 3. Flashcard School (Training Loop)
print(f"Training on {device}...")
for epoch in range(1, 6):
    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()           # Reset gradients
        outputs = model(images)         # Forward pass (make guesses)
        loss = criterion(outputs, labels)
        loss.backward()                 # Backpropagation (learn from mistakes)
        optimizer.step()                # Update weights

        total_loss += loss.item()

    print(f"Epoch {epoch}/5 | Avg Loss: {total_loss / len(train_loader):.4f}")

# 4. The Big Pop Quiz (Evaluation on 10,000 unseen digits)
model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()

accuracy = 100.0 * correct / len(test_data)
print(f"\nPop Quiz Result -> Test Accuracy: {accuracy:.2f}%")

# Save the trained brain for the drawing app
torch.save(model.state_dict(), "mnist_cnn.pth")
print("Saved trained weights to mnist_cnn.pth")