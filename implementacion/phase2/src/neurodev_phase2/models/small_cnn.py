"""CNN de generalidad sin BatchNorm, como exige la especificación de Phase 2."""

from typing import cast

from torch import Tensor, nn


class SmallCNN(nn.Module):
    def __init__(
        self, conv1_channels: int = 32, conv2_channels: int = 64, classes: int = 10
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, conv1_channels, 3)
        self.activation1 = nn.ReLU()
        self.conv2 = nn.Conv2d(conv1_channels, conv2_channels, 3)
        self.activation2 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(conv2_channels, classes)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.activation1(self.conv1(inputs))
        hidden = self.activation2(self.conv2(hidden))
        return cast(Tensor, self.classifier(self.flatten(self.pool(hidden))))
