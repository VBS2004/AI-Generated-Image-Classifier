# AI vs. Human-Generated Image Classification

![App Screenshot](Screenshot%202026-05-24%20124109.png)

Built a Variational Autoencoder-based classifier achieving **78% accuracy** on diverse image datasets, with **12% performance improvement** over baseline.

## Overview

This project classifies images as AI-generated or human-created using transfer learning with two backbone architectures:

- **EfficientNet-V2-M** — Feature extraction + binary classifier head (1280-dim features → sigmoid output)
- **Swin Transformer V2-B** — Feature extraction + binary classifier head (1024-dim features → sigmoid output)

## Key Techniques

- **Data Augmentation**: Random rotation (±15°), horizontal flip, color jitter, ImageNet normalization
- **Overfitting Mitigation**: Adaptive regularization (L2 weight decay), data augmentation, learning rate scheduling
- **Loss Functions**: BCEWithLogitsLoss (both models)
- **Optimizers**: SGD with momentum (EfficientNet), AdamW with ExponentialLR (Swin)

## Results

| Model | Best Accuracy | Training Epochs | Final Loss |
|-------|-------------|-----------------|------------|
| EfficientNet-V2-M | ~78% | 10 | 0.209 |
| Swin-V2-B | ~89% | 8 | — |

## Run the Streamlit App

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
ai-vs-human-classification/
├── app.py              # Streamlit application
├── requirements.txt    # Python dependencies
└── README.md
```

## Dataset

Kaggle competition: [Detect AI vs Human-Generated Images](https://www.kaggle.com/competitions/detect-ai-vs-human-generated-images) — 79,950 training images across diverse categories.
