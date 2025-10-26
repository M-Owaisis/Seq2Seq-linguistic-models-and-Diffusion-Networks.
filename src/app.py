import io
import os
import base64
from typing import Tuple

from PIL import Image
import numpy as np
from flask import Flask, render_template, request, jsonify
import torch

from inference.models import load_generators
from inference.transforms import to_model_tensor, tensor_to_image
from inference.detect import detect_input_domain


CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), 'checkpoints', 'checkpoint_epoch_15.pth'
)


def ensure_checkpoint_exists(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found at {path}. Please verify the path and filename."
        )


def init_models():
    ensure_checkpoint_exists(CHECKPOINT_PATH)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    G_face2sketch, G_sketch2face, img_size = load_generators(CHECKPOINT_PATH, device)
    return G_face2sketch, G_sketch2face, device, img_size


app = Flask(__name__, template_folder='templates', static_folder='static')
G_face2sketch, G_sketch2face, DEVICE, IMG_SIZE = init_models()


@app.route('/')
def index():
    return render_template('index.html')


def _bytes_to_pil(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert('RGB')


def _b64_to_pil(b64_data: str) -> Image.Image:
    if b64_data.startswith('data:image'):
        b64_data = b64_data.split(',', 1)[1]
    image_bytes = base64.b64decode(b64_data)
    return _bytes_to_pil(image_bytes)


def _run_conversion(pil_img: Image.Image) -> Tuple[str, Image.Image]:
    # Decide domain
    domain = detect_input_domain(pil_img)

    # Prepare tensor
    inp_tensor = to_model_tensor(pil_img, IMG_SIZE).to(DEVICE)

    with torch.no_grad():
        if domain == 'sketch':
            out_tensor = G_sketch2face(inp_tensor)
            target_domain = 'face'
        else:
            out_tensor = G_face2sketch(inp_tensor)
            target_domain = 'sketch'

    out_img = tensor_to_image(out_tensor)
    return target_domain, out_img


def _image_to_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


@app.route('/api/convert', methods=['POST'])
def convert_image():
    try:
        # Either 'file' in form-data or 'image' base64 in JSON
        pil_img = None
        if 'file' in request.files:
            pil_img = _bytes_to_pil(request.files['file'].read())
        else:
            data = request.get_json(silent=True) or {}
            if 'image' in data:
                pil_img = _b64_to_pil(data['image'])

        if pil_img is None:
            return jsonify({'error': 'No image provided'}), 400

        target_domain, out_img = _run_conversion(pil_img)
        result_b64 = _image_to_b64(out_img)

        return jsonify({
            'target_domain': target_domain,
            'image_base64': f"data:image/png;base64,{result_b64}",
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5000'))
    app.run(host='0.0.0.0', port=port, debug=False)


