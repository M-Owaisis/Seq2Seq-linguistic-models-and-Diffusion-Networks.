<h1 align="center">Seq2Seq Linguistic Models and Diffusion Networks</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face" />
</p>

> A robust collection of advanced deep learning projects focusing on Generative AI. This repository contains implementations of Sequence-to-Sequence linguistic models, Image-to-Image translation architectures, and cutting-edge Diffusion Networks.

## 🌟 Project Highlights

* **Face-to-Sketch Synthesis with CycleGAN:** Built an unpaired bidirectional Image-to-Image translation model. It converts real human face images into realistic sketches utilizing L1 Cycle Consistency and Identity Losses for stable feature mapping. Successfully trained across 20,000+ image pairs.
* **English-to-Urdu Neural Machine Translation:** Leveraged Meta's highly capable `mBART-50` model to translate text accurately in low-resource environments. The training pipeline utilizes Mixed-Precision (FP16) and Gradient Accumulation, achieving high validation scores on a 24k sentence parallel dataset.
* **Diffusion Processing and Modeling:** Implemented state-of-the-art stochastic latent-space diffusion models for structural image synthesis and processing.

## 📂 Repository Structure

```text
📦 Seq2Seq-linguistic-models-and-Diffusion-Networks
 ┣ 📂 notebooks
 ┃ ┣ 📜 01_CycleGAN_Face_to_Sketch.ipynb      # CycleGAN training and inference
 ┃ ┣ 📜 02_English_to_Urdu_Translation.ipynb  # Sequence Translation pipeline
 ┃ ┗ 📜 03_Diffusion_Modeling.ipynb           # Latent Diffusion methodologies
 ┣ 📂 src                                     # CycleGAN Flask App API
 ┃ ┣ 📂 inference
 ┃ ┣ 📂 static
 ┃ ┣ 📂 templates
 ┃ ┗ 📜 app.py      
 ┣ 📂 docs                                    # Prompts and testing reports
 ┣ 📂 data                                    # Sample files for inference
 ┣ 📜 requirements.txt                        # Project dependencies
 ┗ 📜 README.md
```

## 🛠️ Usage & Installation

A web-based visualizer built with Flask is provided to test the CycleGAN Sketch model.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the API server:**
   ```bash
   cd src
   python app.py
   ```

*To explore the model architectures directly, open the Jupyter Notebooks located in the `notebooks/` directory.*

---
*Maintained by [Muhammad Owais](https://github.com/M-Owaisis)*
