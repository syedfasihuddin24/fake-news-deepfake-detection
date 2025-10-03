import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import joblib

# ======================
# Load Fake News Model
# ======================
news_model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

def predict_news_with_confidence(text):
    X = vectorizer.transform([text])
    try:
        proba = news_model.predict_proba(X)[0]  # probabilities
        classes = list(news_model.classes_)
    except Exception:
        pred = news_model.predict(X)[0]
        classes = list(news_model.classes_)
        proba = [1.0 if c == pred else 0.0 for c in classes]

    prob_map = {str(c): float(p) for c, p in zip(classes, proba)}
    pred_label = news_model.predict(X)[0]

    if str(pred_label) == '1' or pred_label == 1:
        human_label = "Fake News ❌"
    else:
        human_label = "Real News ✅"

    prob_fake = prob_map.get('1', prob_map.get(1, 0.0))
    prob_real = prob_map.get('0', prob_map.get(0, 0.0))

    return human_label, prob_fake, prob_real

# ======================
# Load Deepfake Model
# ======================
@st.cache_resource
def load_deepfake_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load("deepfake_cnn.pth", map_location=torch.device('cpu')))
    model.eval()
    return model

deepfake_model = load_deepfake_model()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_image_with_confidence(img):
    img = Image.open(img).convert("RGB")
    img_t = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = deepfake_model(img_t)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0].cpu().numpy()
        pred = int(probs.argmax())
    prob_fake = float(probs[0])
    prob_real = float(probs[1])

    if pred == 0:
        human_label = "Fake Image ❌"
    else:
        human_label = "Real Image ✅"

    return human_label, prob_fake, prob_real
    
# ======================
# Streamlit UI
# ======================
st.title("📰 Fake News & Deepfake Detection App")
st.caption("AI-powered tool to identify misleading news articles & manipulated images")

option = st.sidebar.selectbox("Choose Detection Type:", ["Fake News (Text)", "Deepfake (Image)"])

if option == "Fake News (Text)":
    st.header("Fake News Detection 📰")
    user_input = st.text_area("Enter a news headline or article:")
    if st.button("Predict News"):
        if user_input.strip() == "":
            st.warning("Please enter some text!")
        else:
            label, p_fake, p_real = predict_news_with_confidence(user_input)
            
            col1, col2 = st.columns(2)
            with col1:
                if "Fake" in label:
                    st.error(label)
                else:
                    st.success(label)

            with col2:
                st.write("### Confidence")
                st.bar_chart({"Fake": [p_fake], "Real": [p_real]})
                st.caption(f"Fake: {p_fake*100:.1f}%, Real: {p_real*100:.1f}%")

elif option == "Deepfake (Image)":
    st.header("Deepfake Detection 🖼️")
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        if st.button("Predict Image"):
            label, p_fake, p_real = predict_image_with_confidence(uploaded_file)
            
            col1, col2 = st.columns(2)
            with col1:
                if "Fake" in label:
                    st.error(label)
                else:
                    st.success(label)

            with col2:
                st.write("### Confidence")
                st.bar_chart({"Fake": [p_fake], "Real": [p_real]})
                st.caption(f"Fake: {p_fake*100:.1f}%, Real: {p_real*100:.1f}%")

# ----------------- FOOTER -----------------
st.markdown(
    """
    <hr style="margin-top:50px; margin-bottom:10px;">
    <div style="text-align:center; color:grey; font-size:13px;">
        © 2025 Fake News & Deepfake Detection | Developed by Fasih
    </div>
    """,
    unsafe_allow_html=True
)