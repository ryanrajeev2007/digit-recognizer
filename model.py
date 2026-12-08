import torch.nn as nn

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Magic Magnifying Glass: extracts spatial shapes from 28x28 images
        self.features = nn.Sequential(
            # Layer 1: Detects basic edges and lines -> shrinks 28x28 to 14x14
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Layer 2: Combines edges into loops and curves -> shrinks 14x14 to 7x7
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Decision Brain: maps extracted shapes to 10 digit scores (0-9)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)