# Animal Face Classification with PyTorch

A convolutional neural network that classifies animal face images into **cat**, **dog**, or **wild** with **96.36% test accuracy**. Built end-to-end in PyTorch — from data loading and a custom CNN to GPU training, evaluation, and TorchScript export for inference.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C)
![License](https://img.shields.io/badge/License-MIT-green)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.36%25-brightgreen)

---

## Highlights

- Custom 3-layer CNN trained from scratch (no transfer learning)
- ~16,130 images from the [AFHQ Animal Faces](https://www.kaggle.com/datasets/andrewmvd/animal-faces) dataset
- 70 / 15 / 15 train–validation–test split
- GPU-accelerated training (CUDA)
- Model exported with **TorchScript** for portable inference
- Clear training curves for loss and accuracy across 15 epochs

---

## Results

| Metric | Value |
| --- | --- |
| Test accuracy | **96.36%** |
| Peak validation accuracy | **96.74%** (epoch 11) |
| Final training accuracy | 99.65% |
| Epochs | 15 |
| Parameters | ~4.29M |

The model converges quickly (≈81% train / 92% val after epoch 1) and stays well-generalized through training, with validation accuracy tracking training closely.

---

## Architecture

Input images are resized to **128×128** RGB tensors and passed through:

| Layer | Details |
| --- | --- |
| Conv2d + MaxPool + ReLU | 3 → 32 channels |
| Conv2d + MaxPool + ReLU | 32 → 64 channels |
| Conv2d + MaxPool + ReLU | 64 → 128 channels |
| Flatten | 128 × 16 × 16 |
| Linear + output | 128 → **3** classes |

**Training setup:** Adam (`lr=0.001`), CrossEntropyLoss, batch size 32.

---

## Project structure

```text
Animal Classification/
├── image_classification.ipynb      # Full training & evaluation pipeline
├── animal_classification_model.pt  # TorchScript-exported model (~17 MB)
├── label_classes.npy               # Class labels: cat, dog, wild
├── requirements.txt
├── .gitignore
└── README.md
```

The Kaggle dataset (`animal-faces/`) is downloaded at runtime and is not committed to the repo.

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/Tech-Watt/animal-face-classification.git
cd animal-face-classification
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Install a CUDA-enabled PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) if you have an NVIDIA GPU.

### 4. Kaggle credentials

The notebook downloads the dataset with [`opendatasets`](https://github.com/JovianML/opendatasets). You’ll need a free Kaggle account and API token (`kaggle.json`) when prompted on first run.

---

## Usage

### Train / evaluate

Open and run the notebook:

```bash
jupyter notebook image_classification.ipynb
```

The notebook covers:

1. Dataset download from Kaggle  
2. Dataframe construction and train/val/test split  
3. Custom `Dataset` + `DataLoader`  
4. CNN definition and `torchsummary`  
5. Training loop with loss/accuracy logging  
6. Test-set evaluation  
7. Single-image prediction  
8. TorchScript export (`animal_classification_model.pt`)

### Inference with the saved model

```python
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder

device = "cuda" if torch.cuda.is_available() else "cpu"

model = torch.jit.load("animal_classification_model.pt", map_location=device)
model.eval()

classes = np.load("label_classes.npy", allow_pickle=True)
label_encoder = LabelEncoder()
label_encoder.classes_ = classes

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.ConvertImageDtype(torch.float),
])

image = Image.open("path/to/image.jpg").convert("RGB")
x = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    pred = torch.argmax(model(x), dim=1).item()

print(label_encoder.inverse_transform([pred])[0])  # e.g. "cat"
```

---

## Tech stack

- **Python** — core language  
- **PyTorch / torchvision** — model, training, transforms  
- **NumPy / Pandas** — data handling  
- **scikit-learn** — label encoding  
- **Pillow** — image I/O  
- **Matplotlib** — training curves  
- **opendatasets** — Kaggle download  
- **torchsummary** — architecture inspection  

---

## Dataset

[Animal Faces (AFHQ)](https://www.kaggle.com/datasets/andrewmvd/animal-faces) — high-quality face crops of cats, dogs, and wildlife. Used here with a custom 70/15/15 split over the full image set (~16.1k samples).

---

## What I learned / demonstrated

- Building a CNN from scratch in PyTorch (`nn.Module`)  
- Custom datasets, dataloaders, and GPU training loops  
- Monitoring train vs. validation loss/accuracy to spot overfitting  
- Exporting models with TorchScript for reusable inference  
- End-to-end ML workflow: data → train → evaluate → deploy artifact  

---

## License

This project is licensed under the [MIT License](LICENSE).
