from typing import Literal
import numpy as np
from PIL import Image, ImageFilter


def _edge_density(img: Image.Image) -> float:
    # Use PIL's FIND_EDGES as a simple, fast heuristic
    gray = img.convert('L')
    edges = gray.filter(ImageFilter.FIND_EDGES)
    arr = np.asarray(edges, dtype=np.float32) / 255.0
    # Density = proportion of strong edges
    return float((arr > 0.3).mean())


def _color_variance(img: Image.Image) -> float:
    arr = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    # Variance across channels and spatial dims
    return float(arr.var())


def detect_input_domain(img: Image.Image) -> Literal['sketch', 'face']:
    # Basic heuristic: sketches have high edge density, low color variance
    ed = _edge_density(img)
    cv = _color_variance(img)

    # Tuned simple thresholds; robust enough for this demo
    if ed >= 0.10 and cv < 0.015:
        return 'sketch'
    return 'face'


