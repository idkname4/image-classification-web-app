import io
from pathlib import Path
import sys
import numpy as np
import io as _io

import streamlit as st
from PIL import Image

# Ensure project root is on sys.path so `src` is importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ImageNetClassifier
from src.inference import TransferLearningClassifier
from src.gradcam import GradCAM


st.set_page_config(
    page_title="Image Classification Demo",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 Image Classification (ResNet50)")
st.caption("Switch between ImageNet pretrained and your fine-tuned model.")


@st.cache_resource(show_spinner=False)
def load_imagenet_model() -> ImageNetClassifier:
    return ImageNetClassifier()


@st.cache_resource(show_spinner=False)
def load_finetuned_model(artifacts_dir: str | Path) -> TransferLearningClassifier:
    return TransferLearningClassifier(artifacts_dir)


artifacts_dir = Path("artifacts")
has_artifacts = (artifacts_dir / "best_model.pt").exists() and (
    artifacts_dir / "idx_to_class.json"
).exists()

# Place model source selector at the top (not in sidebar)
model_choice = st.radio(
    "Model source",
    options=(
        "ImageNet pretrained",
        "Fine-tuned (artifacts)" if has_artifacts else "Fine-tuned (not found)",
    ),
    index=0,
)

if model_choice.startswith("Fine-tuned") and has_artifacts:
    model = load_finetuned_model(artifacts_dir)
else:
    model = load_imagenet_model()

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"]) 

if uploaded is not None:
    image_bytes = uploaded.read()
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to read image: {exc}")
        st.stop()

    col_input, col_pred = st.columns([1, 1])
    with col_input:
        st.image(image, caption="Input image", use_column_width=True)

    with st.spinner("Running inference..."):
        predictions = model.predict(image, topk=5)

    with col_pred:
        st.subheader("Top Predictions")
        for label, probability in predictions:
            st.write(label)
            st.progress(min(1.0, float(probability)))

    st.subheader("Grad-CAM")
    alpha = st.slider("Overlay opacity", min_value=0.2, max_value=0.9, value=0.5, step=0.05)
    try:
        # Build a preprocess consistent with the active model
        if isinstance(model, TransferLearningClassifier):
            preprocess = model.preprocess
            torch_model = model.model
        else:
            # ImageNetClassifier
            preprocess = model.preprocess
            torch_model = model.model

        input_tensor = preprocess(image).unsqueeze(0).to(torch_model.device)
        cam_generator = GradCAM(torch_model, target_layer_name="layer4")
        cam = cam_generator.generate(input_tensor)
        result = GradCAM.to_images(cam, input_tensor, alpha=alpha)

        col_overlay, col_heat = st.columns([1, 1])
        with col_overlay:
            st.image(result.overlay, caption="Grad-CAM Overlay", use_column_width=True)
            buf_overlay = _io.BytesIO()
            result.overlay.save(buf_overlay, format="PNG")
            st.download_button("Download overlay", data=buf_overlay.getvalue(), file_name="gradcam_overlay.png", mime="image/png")
        with col_heat:
            st.image(result.heatmap, caption="Grad-CAM Heatmap", use_column_width=True)
            buf_heat = _io.BytesIO()
            result.heatmap.save(buf_heat, format="PNG")
            st.download_button("Download heatmap", data=buf_heat.getvalue(), file_name="gradcam_heatmap.png", mime="image/png")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Grad-CAM not available for this model: {exc}")
else:
    st.info("Upload a JPG or PNG image to get predictions.")


