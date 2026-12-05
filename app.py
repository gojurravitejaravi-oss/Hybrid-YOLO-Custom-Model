import os

os.environ["KERAS_BACKEND"] = "torch"  # run Keras on PyTorch: TensorFlow + PyTorch together can crash

import numpy as np
import streamlit as st
from keras.models import load_model
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

CLASSES = ["Cat", "Dog"]  # output order of model.h5
PETS = {"cat", "dog"}

st.set_page_config(page_title="Hybrid YOLO + Classifier", page_icon="🐾")
st.title("🐾 Hybrid YOLO + Cat/Dog Classifier")
st.write("YOLOv8 finds objects. Each cat or dog it finds is cropped and checked by a custom classifier.")


@st.cache_resource
def load_models():
    return YOLO("yolov8n.pt"), load_model("model.h5", compile=False)


def classify(crop):
    x = np.array(crop.resize((224, 224)), dtype="float32")[None] / 255.0
    probs = classifier.predict(x, verbose=0)[0]
    best = int(np.argmax(probs))
    return CLASSES[best], float(probs[best])


detector, classifier = load_models()
min_conf = st.slider("Minimum detection confidence", 0.10, 0.90, 0.25)
uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    except Exception:
        st.error("Could not read this image.")
        st.stop()

    result = detector.predict(image, conf=min_conf, verbose=False)[0]
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    width = max(2, image.width // 250)
    rows, pets = [], []

    for number, box in enumerate(result.boxes, 1):
        name = detector.names[int(box.cls)]
        xy = [int(v) for v in box.xyxy[0].tolist()]
        row = {"#": number, "YOLO object": name, "YOLO confidence": f"{float(box.conf):.0%}",
               "Classifier": "not used", "Classifier score": "-"}
        if name in PETS:
            crop = image.crop(xy)
            label, score = classify(crop)
            if score < 0.80:
                label = "Unsure"
            row["Classifier"], row["Classifier score"] = label, f"{score:.1%}"
            pets.append((crop, f"#{number}: YOLO says {name}, classifier: {label.lower()} (top score {score:.1%})"))
        draw.rectangle(xy, outline="red" if name in PETS else "yellow", width=width)
        draw.text((xy[0] + 4, xy[1] + 4), f"#{number} {name}", fill="white", stroke_width=2, stroke_fill="black")
        rows.append(row)

    st.image(marked, caption="Detections")
    if not rows:
        st.info("No objects found. Try lowering the confidence slider.")
    else:
        st.table(rows)
        if not pets:
            st.info("No cat or dog found, so the custom classifier was not used.")
        for crop, text in pets:
            st.image(crop, caption=text, width=300)
