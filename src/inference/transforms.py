from typing import Tuple
import torch
import torchvision.transforms as T
from PIL import Image


def _build_transforms(img_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def to_model_tensor(pil_img: Image.Image, img_size: int) -> torch.Tensor:
    t = _build_transforms(img_size)
    return t(pil_img).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    # tensor: 1x3xHxW in [-1,1]
    x = tensor.detach().cpu().clamp(-1, 1)
    x = (x * 0.5) + 0.5
    x = x.squeeze(0)
    x = T.ToPILImage()(x)
    return x


