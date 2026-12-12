import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet_v2 import preprocess_input

# Page configuration
st.set_page_config(
    page_title="DeepFER - Facial Emotion Recognition",
    page_icon="😊",
    layout="centered"
)

# Emotion labels (alphabetical order matching flow_from_directory)
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Resolve model path relative to app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "emotion_recognition_model_v3.h5")

@st.cache_resource
def get_emotion_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return load_model(MODEL_PATH, compile=False)

@st.cache_resource
def get_face_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

def predict_emotion(face_img, model):
    resized = cv2.resize(face_img, (224, 224))
    rgb_face = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(rgb_face.astype("float32"), axis=0)
    img_array = preprocess_input(img_array)
    preds = model.predict(img_array, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    return EMOTION_LABELS[top_idx], float(preds[top_idx]), preds

st.title("DeepFER: Facial Emotion Recognition")
st.write("Upload an image or capture a photo via webcam to detect facial expressions in real time.")

model = get_emotion_model()
face_cascade = get_face_cascade()

if model is None:
    st.error(
        f"Model file not found at `{MODEL_PATH}`. "
        "Please place `emotion_recognition_model_v3.h5` in the project root folder."
    )
    st.stop()

input_mode = st.radio("Select Input Source:", ["Upload Image", "Webcam Capture"], horizontal=True)

uploaded_file = None
if input_mode == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
else:
    uploaded_file = st.camera_input("Take a picture")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )

    annotated_img = img_bgr.copy()

    if len(faces) == 0:
        st.warning("No face detected via Haar Cascade. Running prediction on the full image.")
        emotion, conf, probs = predict_emotion(img_bgr, model)
        st.subheader(f"Predicted Emotion: **{emotion}** ({conf * 100:.2f}%)")
        st.bar_chart(dict(zip(EMOTION_LABELS, probs)))
    else:
        for (x, y, w, h) in faces:
            face_roi = img_bgr[y:y+h, x:x+w]
            emotion, conf, probs = predict_emotion(face_roi, model)

            cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label_text = f"{emotion} ({conf * 100:.1f}%)"
            cv2.putText(
                annotated_img, label_text, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

        st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), caption="Detection Result", use_container_width=True)
        st.subheader(f"Primary Detected Emotion: **{emotion}** ({conf * 100:.2f}%)")
        st.bar_chart(dict(zip(EMOTION_LABELS, probs)))