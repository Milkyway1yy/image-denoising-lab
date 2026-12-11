from torch import nn


class DnCNN(nn.Module):
    """Residual DnCNN: predict_noise returns noise; forward returns the restored image."""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 64, 3, padding=1), nn.ReLU()]
        for _ in range(15):
            layers.extend(
                [
                    nn.Conv2d(64, 64, 3, padding=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(),
                ]
            )
        layers.append(nn.Conv2d(64, 1, 3, padding=1))
        self.layers = nn.Sequential(*layers)

    def predict_noise(self, noisy):
        return self.layers(noisy)

    def forward(self, noisy):
        return noisy - self.predict_noise(noisy)
