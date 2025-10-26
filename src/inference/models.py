from typing import Tuple
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self, in_channels: int = 3, num_residual_blocks: int = 6):
        super().__init__()

        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        ]

        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            layers += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features * 2

        for _ in range(num_residual_blocks):
            layers.append(ResidualBlock(in_features))

        out_features = in_features // 2
        for _ in range(2):
            layers += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features // 2

        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def load_generators(checkpoint_path: str, device: torch.device) -> Tuple[Generator, Generator, int]:
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Default to 128 and 6 res blocks as per training notebook
    num_residual_blocks = checkpoint.get('config', {}).get('NUM_RESIDUAL_BLOCKS', 6)
    img_size = checkpoint.get('config', {}).get('IMG_SIZE', 128)

    G_face2sketch = Generator(num_residual_blocks=num_residual_blocks).to(device)
    G_sketch2face = Generator(num_residual_blocks=num_residual_blocks).to(device)

    # Support both full training checkpoint and packed final_models.pth style
    if 'G_face2sketch' in checkpoint and 'G_sketch2face' in checkpoint:
        G_face2sketch.load_state_dict(checkpoint['G_face2sketch'])
        G_sketch2face.load_state_dict(checkpoint['G_sketch2face'])
    elif 'state_dict' in checkpoint:
        # Fallback if a single-state dict style was used (unlikely in this notebook)
        G_face2sketch.load_state_dict(checkpoint['state_dict'])
        G_sketch2face.load_state_dict(checkpoint['state_dict'])
    else:
        # Training checkpoint structure
        G_face2sketch.load_state_dict(checkpoint['G_face2sketch'])
        G_sketch2face.load_state_dict(checkpoint['G_sketch2face'])

    G_face2sketch.eval()
    G_sketch2face.eval()
    for m in [G_face2sketch, G_sketch2face]:
        for p in m.parameters():
            p.requires_grad_(False)

    return G_face2sketch, G_sketch2face, img_size


