from torch import nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(   # finds patterns in the image
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 48 -> 24
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 24 -> 12
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 12 -> 6
        )
        self.classifier = nn.Sequential( # decides the expression
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128), nn.ReLU(),
            nn.Linear(128, 7),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
