
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import json
from pathlib import Path

st.set_page_config(
    page_title="Vehicle Damage Detection",
    page_icon="🚗",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "vehicle_damage_resnet18.pth"
CLASSES_PATH = BASE / "models" / "classes.json"

st.title("🚗 Vehicle Damage Detection System")
st.write("Deep Learning-Based Vehicle Damage Classification for Automated Insurance Claim Assessment")

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(CLASSES_PATH, "r") as f:
        classes = json.load(f)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, classes, device

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

st.sidebar.header("Project Information")
st.sidebar.write("Model: ResNet18")
st.sidebar.write("Dataset: CarDD")
st.sidebar.write("Damage Categories: 6")

uploaded_file = st.file_uploader(
    "Upload a vehicle damage image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Vehicle Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Vehicle Damage", type="primary"):
        try:
            model, classes, device = load_model()

            input_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                confidence, predicted_index = torch.max(probabilities, dim=0)

            predicted_class = classes[predicted_index.item()]

            st.success("Damage Classification Completed")

            col1, col2 = st.columns(2)
            col1.metric("Predicted Damage", predicted_class.replace("_", " ").title())
            col2.metric("Confidence", f"{confidence.item() * 100:.2f}%")

            st.subheader("Class-wise Prediction")
            for name, score in zip(classes, probabilities.cpu().tolist()):
                st.write(f"{name.replace('_', ' ').title()}: {score * 100:.2f}%")
                st.progress(float(score))

            st.info(
                "This is an AI-based damage category classification result. "
                "It is a prototype and not an automatic insurance claim approval."
            )

        except Exception as e:
            st.error(f"Error loading model or predicting image: {e}")

else:
    st.info("Upload a vehicle image to begin damage classification.")

st.divider()
st.caption("Deep Learning Project | ResNet18 | PyTorch | Streamlit")
