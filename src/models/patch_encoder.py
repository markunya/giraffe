import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, groups: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels and stride == 1 else
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_channels),
            )
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(x) + self.shortcut(x))


def build_patch_encoder(
    pair_channels: int, channels: tuple[int, ...], norm_groups: int
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(pair_channels, channels[0], 3, padding=1, bias=False),
        nn.GroupNorm(norm_groups, channels[0]),
        nn.ReLU(),
    ]
    in_channels = channels[0]
    for index, out_channels in enumerate(channels):
        layers.append(ResidualBlock(
            in_channels, out_channels, stride=1 if index == 0 else 2,
            groups=norm_groups,
        ))
        in_channels = out_channels
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(start_dim=1)])
    return nn.Sequential(*layers)
