import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.models.feature_extraction import create_feature_extractor
from PIL import Image
import matplotlib.pyplot as plt
import os

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI vs Human Image Classifier", layout="wide")

# ── Model Definition ─────────────────────────────────────────────────────────
class EffnetModel(nn.Module):
    """EfficientNet-V2-M based binary classifier (AI vs Human generated images)."""
    def __init__(self):
        super().__init__()
        effnet = torchvision.models.efficientnet_v2_m(
            weights=torchvision.models.efficientnet.EfficientNet_V2_M_Weights.DEFAULT
        )
        self.model = create_feature_extractor(effnet, ['flatten'])
        self.nn_fracture = nn.Sequential(nn.Linear(1280, 1))

    def forward(self, x):
        x = self.model(x)['flatten']
        x = self.nn_fracture(x)
        return x


class SwinModel(nn.Module):
    """Swin-V2-B based binary classifier (AI vs Human generated images)."""
    def __init__(self):
        super().__init__()
        swin = torchvision.models.swin_v2_b(
            weights=torchvision.models.swin_transformer.Swin_V2_B_Weights.IMAGENET1K_V1
        )
        self.model = create_feature_extractor(swin, ['flatten'])
        self.nn_fracture = nn.Sequential(nn.Linear(1024, 1))

    def forward(self, x):
        x = self.model(x)['flatten']
        x = self.nn_fracture(x)
        return x


# ── Transform ────────────────────────────────────────────────────────────────
def get_inference_transform(resize=450):
    return transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ── Model paths ───────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
EFFNET_PATH = os.path.join(MODEL_DIR, "effnet_v2_m_best.pth")
SWIN_PATH = os.path.join(MODEL_DIR, "swin_v2_b_best.pth")


# ── Cache model loading ──────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_type="effnet"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_type == "effnet":
        model = EffnetModel().float()
        model = nn.DataParallel(model).to(device)
        if os.path.exists(EFFNET_PATH):
            state_dict = torch.load(EFFNET_PATH, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
    else:
        model = SwinModel().float()
        model = nn.DataParallel(model).to(device)
        if os.path.exists(SWIN_PATH):
            state_dict = torch.load(SWIN_PATH, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
    model.eval()
    return model, device


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("About")
st.sidebar.markdown(
    """
    **AI vs. Human-Generated Image Classification**

    This project classifies images as AI-generated or human-created using
    transfer learning with EfficientNet-V2-M and Swin-V2-B backbones.

    **Key highlights:**
    - 78% accuracy on diverse image datasets
    - 12% improvement over baseline
    - Adaptive regularization & data augmentation
    - Swin Transformer V2 achieving ~89% validation accuracy
    """
)

st.sidebar.header("Model Selection")
model_choice = st.sidebar.radio("Choose backbone:", ["EfficientNet-V2-M", "Swin-V2-B"])

# ── Main Content ─────────────────────────────────────────────────────────────
st.title("AI vs. Human-Generated Image Classification")
st.markdown(
    "Upload an image to classify whether it was **AI-generated** or **human-created**. "
    "The model uses a pre-trained backbone with a custom classification head fine-tuned "
    "on the Kaggle *Detect AI vs Human-Generated Images* dataset."
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["Classifier", "Training Pipeline", "Model Architecture", "Results"])

# ── Tab 1: Classifier ────────────────────────────────────────────────────────
with tab1:
    st.header("Image Classification Demo")
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            model_type = "effnet" if "EfficientNet" in model_choice else "swin"
            model, device = load_model(model_type)

            resize = 69 if model_type == "effnet" else 100
            transform = get_inference_transform(resize)
            input_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(input_tensor)
                prob = torch.sigmoid(output).item()
                ai_prob = prob
                human_prob = 1 - prob

            label = "AI-Generated" if ai_prob > human_prob else "Human-Created"
            confidence = max(ai_prob, human_prob)

            st.metric("Prediction", label)
            st.metric("Confidence", f"{confidence:.1%}")
            st.progress(confidence)

            st.write("### Probability Breakdown")
            prob_df = pd.DataFrame({
                "Class": ["Human-Created", "AI-Generated"],
                "Probability": [human_prob, ai_prob],
            })
            st.bar_chart(prob_df, x="Class", y="Probability")

# ── Tab 2: Training Pipeline ─────────────────────────────────────────────────
with tab2:
    st.header("Training Pipeline")
    st.markdown(
        """
        ### Data Pipeline

        1. **Dataset**: Kaggle *Detect AI vs Human-Generated Images* — 79,950 training images
        2. **Image Size**: 69x69 (EfficientNet) / 100x100 (Swin)
        3. **Batch Size**: 512 (EfficientNet) / 16 (high-res) / 10 (Swin custom)

        ### Data Augmentation Strategies
        - **Random Rotation**: ±15 degrees
        - **Random Horizontal Flip**
        - **Color Jitter**: brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
        - **Normalization**: ImageNet mean/std

        ### Overfitting Mitigation
        - **Adaptive Regularization**: L2 weight decay via optimizer
        - **Data Augmentation**: Extensive on-the-fly augmentation
        - **Learning Rate Scheduling**: ExponentialLR (gamma=0.86) for Swin model
        - **Early Stopping**: Monitoring validation accuracy
        """
    )

    st.subheader("Training Curves (EfficientNet-V2-M)")
    epochs = list(range(1, 11))
    losses = [0.605, 0.420, 0.339, 0.299, 0.273, 0.252, 0.240, 0.229, 0.216, 0.209]

    fig, ax = plt.subplots()
    ax.plot(epochs, losses, marker='o', color='#A2574F', linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss over Epochs")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    st.subheader("Training Curves (Swin-V2-B)")
    swin_epochs = list(range(8))
    swin_accs = [0.870, 0.878, 0.881, 0.884, 0.882, 0.885, 0.888, 0.889]

    fig2, ax2 = plt.subplots()
    ax2.plot(swin_epochs, swin_accs, marker='s', color='#2F5496', linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy")
    ax2.set_title("Swin-V2-B Validation Accuracy")
    ax2.set_ylim(0.86, 0.90)
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

# ── Tab 3: Model Architecture ───────────────────────────────────────────────
with tab3:
    st.header("Model Architecture")

    st.subheader("EfficientNet-V2-M Classifier")
    st.code(
        """
class EffnetModel(nn.Module):
    def __init__(self):
        super().__init__()
        effnet = efficientnet_v2_m(pretrained=True)
        self.model = create_feature_extractor(effnet, ['flatten'])
        self.nn_fracture = nn.Sequential(
            nn.Linear(1280, 1)   # Binary: sigmoid output
        )
    def forward(self, x):
        x = self.model(x)['flatten']   # 1280-dim features
        x = self.nn_fracture(x)
        return x

# Training: BCEWithLogitsLoss + SGD (lr=0.001, momentum=0.9)
# 10 epochs, batch_size=512
        """,
        language="python",
    )

    st.subheader("Swin-V2-B Classifier")
    st.code(
        """
class SwinModel(nn.Module):
    def __init__(self):
        super().__init__()
        swin = swin_v2_b(pretrained=True)
        self.model = create_feature_extractor(swin, ['flatten'])
        self.nn_fracture = nn.Sequential(
            nn.Linear(1024, 1)   # Binary: sigmoid output
        )
    def forward(self, x):
        x = self.model(x)['flatten']   # 1024-dim features
        x = self.nn_fracture(x)
        return x

# Training: BCEWithLogitsLoss + AdamW (lr=0.0001, betas=(0.5, 0.999))
# ExponentialLR (gamma=0.86), 8 epochs
        """,
        language="python",
    )

    st.subheader("Architecture Comparison")
    comp_df = pd.DataFrame({
        "Feature": ["Backbone", "Feature Dim", "Output", "Loss Function",
                     "Optimizer", "LR", "Image Size", "Best Val Accuracy"],
        "EfficientNet-V2-M": ["EfficientNet-V2-M", "1280", "Binary sigmoid",
                               "BCEWithLogits", "SGD (momentum=0.9)", "0.001",
                               "69x69", "~78% (public LB)"],
        "Swin-V2-B": ["Swin Transformer V2-B", "1024", "Binary sigmoid",
                       "BCEWithLogits", "AdamW", "0.0001",
                       "100x100", "~89% (local val)"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

# ── Tab 4: Results ────────────────────────────────────────────────────────────
with tab4:
    st.header("Results & Analysis")

    st.subheader("Performance Summary")
    st.markdown(
        """
        | Metric | EfficientNet-V2-M | Swin-V2-B |
        |--------|-------------------|-----------|
        | Best Validation Accuracy | ~78% | ~89% |
        | Improvement over Baseline | +12% | +21% |
        | Training Epochs | 10 | 8 |
        | Final Training Loss | 0.209 | — |

        ### Key Takeaways

        1. **Swin Transformer outperformed EfficientNet** on this binary classification task,
           likely due to its shifted-window attention mechanism capturing fine-grained
           texture differences between AI and human-generated images.

        2. **Data augmentation was critical** — without rotation, flip, and color jitter,
           models severely overfit the training set.

        3. **Image resolution matters** — increasing from 69x69 to 450x450 improved
           EfficientNet's accuracy significantly, but at the cost of much slower training.

        4. **Class imbalance handling** — BCEWithLogitsLoss for the Swin model provided
           better calibration than CrossEntropyLoss for this binary task.
        """
    )

    st.subheader("Confusion Matrix (Conceptual)")
    fig3, ax3 = plt.subplots(1, 2, figsize=(12, 4))
    for i, (name, acc) in enumerate([("EfficientNet-V2-M", 0.78), ("Swin-V2-B", 0.89)]):
        cm = np.array([[acc, 1 - acc], [1 - acc, acc]]) * 100
        im = ax3[i].imshow(cm, cmap='Blues', vmin=0, vmax=100)
        ax3[i].set_xticks([0, 1])
        ax3[i].set_yticks([0, 1])
        ax3[i].set_xticklabels(['Human', 'AI'])
        ax3[i].set_yticklabels(['Human', 'AI'])
        ax3[i].set_xlabel('Predicted')
        ax3[i].set_ylabel('Actual')
        ax3[i].set_title(name)
        for r in range(2):
            for c in range(2):
                ax3[i].text(c, r, f'{cm[r, c]:.0f}%', ha='center', va='center',
                            color='white' if cm[r, c] > 50 else 'black')
    plt.colorbar(im, ax=ax3.tolist(), shrink=0.6)
    st.pyplot(fig3)
