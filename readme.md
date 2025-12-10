# Multi-Label Image Classification with Vision Transformers (ViT) and CNNs
This repository contains implementations for training and inference of multi-label image classification models using Vision Transformers (ViT) and Convolutional Neural Networks (CNNs). The models are designed to classify images into multiple categories simultaneously.
## Features
- Training scripts for ViT and CNN models on multi-label datasets.
- Inference scripts for predicting labels on new images.
- Data preprocessing and augmentation.
- Label decoding for multi-label outputs.
## Requirements
- Python 3.7+
- PyTorch
- torchvision
- timm
- PILlow
- rembg
- tqdm
## Installation
1. Clone the repository:
   ```bash
   git clone
    cd your-repo-name
    ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
## Usage
### Training
To train a ViT model for multi-label classification, run:
```bash
python boxes/train_vit_multilabel.py
```
To train a CNN model for multi-label classification, run:
```bash
python boxes/train_cnn_multilabel.py
```
### Inference
To perform inference using the trained ViT model, run:
```bash
python boxes/inference_vit_multilable.py
```
To perform inference using the trained CNN model, run:
```bash
python boxes/inference_cnn_multilable.py
```
## Configuration
You can modify the configuration parameters in the `Config` dataclass in the training scripts to customize dataset paths, model names, image sizes, and batch sizes.