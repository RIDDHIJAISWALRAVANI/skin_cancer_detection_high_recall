import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import timm
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import json
import cv2
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= LOAD MODELS =================
@st.cache_resource
def load_models():

    efficientnet_model = timm.create_model('efficientnet_b3', pretrained=False)
    efficientnet_model.classifier = nn.Linear(
        efficientnet_model.classifier.in_features, 2
    )
    efficientnet_model.load_state_dict(torch.load("efficientnet_b3_skin.pth", map_location=device))
    efficientnet_model.to(device).eval()

    densenet_model = models.densenet121(pretrained=False)
    densenet_model.classifier = nn.Linear(
        densenet_model.classifier.in_features, 2
    )
    densenet_model.load_state_dict(torch.load("densenet121_skin.pth", map_location=device))
    densenet_model.to(device).eval()

    with open("ensemble_config.json") as f:
        config = json.load(f)

    return efficientnet_model, densenet_model, config

efficientnet_model, densenet_model, config = load_models()

# ================= TRANSFORM =================
IMG_SIZE = 300
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ================= GRAD-CAM =================
def generate_gradcam(model, image_tensor, target_layer):

    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, input, output):
        activations.append(output)

    handle_fw = target_layer.register_forward_hook(forward_hook)
    handle_bw = target_layer.register_backward_hook(backward_hook)

    output = model(image_tensor)
    class_idx = output.argmax(dim=1)
    loss = output[:, class_idx]
    model.zero_grad()
    loss.backward()

    grad = gradients[0]
    act = activations[0]

    weights = torch.mean(grad, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * act, dim=1).squeeze()
    cam = F.relu(cam)

    cam = cam.detach().cpu().numpy()
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam = cam - cam.min()
    cam = cam / cam.max()

    handle_fw.remove()
    handle_bw.remove()

    return cam

# ================= UI =================
st.title("Skin Cancer Detection Ensemble (High Recall Optimized)")
st.warning("This tool is for research purposes only. Not a medical diagnosis system.")

uploaded_file = st.file_uploader("Upload a skin lesion image", type=["jpg","png","jpeg"])

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        eff_out = efficientnet_model(input_tensor)
        den_out = densenet_model(input_tensor)

        eff_prob = F.softmax(eff_out, dim=1)[:,1]
        den_prob = F.softmax(den_out, dim=1)[:,1]

        ensemble_prob = (
            config["w_eff"] * eff_prob +
            config["w_den"] * den_prob
        )

        prediction = (ensemble_prob >= config["threshold"]).int()

    st.subheader("Prediction Result")

    if prediction.item() == 1:
        st.error(f"⚠️ Malignant (Probability: {ensemble_prob.item():.4f})")
    else:
        st.success(f"✅ Benign (Probability: {ensemble_prob.item():.4f})")

    # ================= GRAD-CAM VIS =================
    st.subheader("Grad-CAM Visualization (EfficientNet-B3)")

    target_layer = efficientnet_model.conv_head
    cam = generate_gradcam(efficientnet_model, input_tensor, target_layer)

    image_np = np.array(image.resize((IMG_SIZE, IMG_SIZE))) / 255.0
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = heatmap / 255.0

    overlay = 0.6 * image_np + 0.4 * heatmap
    overlay = np.clip(overlay, 0, 1)

    st.image(overlay, caption="Grad-CAM Heatmap", use_column_width=True)
