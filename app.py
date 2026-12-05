import ast

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

CLASSES = ["Cat", "Dog"]  # output order of the custom classifier
PETS = {"cat", "dog"}
SIZE = 640

st.set_page_config(page_title="Hybrid YOLO + Classifier", page_icon="🐾")
st.title("🐾 Hybrid YOLO + Cat/Dog Classifier")
st.write("YOLOv8 finds objects. Each cat or dog it finds is cropped and checked by a custom classifier.")


@st.cache_resource
def load_models():
    providers = ["CPUExecutionProvider"]
    detector = ort.InferenceSession("yolov8n.onnx", providers=providers)
    classifier = ort.InferenceSession("classifier.onnx", providers=providers)
    names = ast.literal_eval(detector.get_modelmeta().custom_metadata_map["names"])
    return detector, classifier, names


def run(session, x):
    return session.run(None, {session.get_inputs()[0].name: x})[0]


def overlap(box, others):
    left_top = np.maximum(box[:2], others[:, :2])
    right_bottom = np.minimum(box[2:], others[:, 2:])
    inter = np.prod(np.clip(right_bottom - left_top, 0, None), axis=1)
    area = np.prod(box[2:] - box[:2]) + np.prod(others[:, 2:] - others[:, :2], axis=1)
    return inter / (area - inter + 1e-9)


def detect(image, min_conf):
    # Resize while keeping the shape, then pad to a 640 x 640 square
    scale = min(SIZE / image.width, SIZE / image.height)
    w, h = round(image.width * scale), round(image.height * scale)
    left, top = (SIZE - w) // 2, (SIZE - h) // 2
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    canvas.paste(image.resize((w, h), Image.BILINEAR), (left, top))
    x = np.asarray(canvas, dtype="float32").transpose(2, 0, 1)[None] / 255.0

    output = run(detector, x)[0].T
    scores = output[:, 4:].max(axis=1)
    keep = scores >= min_conf
    output, scores = output[keep], scores[keep]
    labels = output[:, 4:].argmax(axis=1)
    centre, size = output[:, :2], output[:, 2:4]
    boxes = np.hstack([centre - size / 2, centre + size / 2])
    boxes = (boxes - [left, top, left, top]) / scale
    boxes = np.clip(boxes, 0, [image.width, image.height] * 2)

    # Remove duplicate boxes of the same class (non-maximum suppression)
    order = scores.argsort()[::-1]
    found = []
    while order.size:
        i, rest = order[0], order[1:]
        found.append((names[int(labels[i])], float(scores[i]), [int(v) for v in boxes[i]]))
        duplicate = (overlap(boxes[i], boxes[rest]) > 0.7) & (labels[rest] == labels[i])
        order = rest[~duplicate]
    return found


def classify(crop):
    x = np.asarray(crop.resize((224, 224)), dtype="float32")[None] / 255.0
    probs = run(classifier, x)[0]
    best = int(np.argmax(probs))
    return CLASSES[best], float(probs[best])


detector, classifier, names = load_models()
min_conf = st.slider("Minimum detection confidence", 0.10, 0.90, 0.25)
uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    except Exception:
        st.error("Could not read this image.")
        st.stop()
    image.thumbnail((1280, 1280))

    found = detect(image, min_conf)
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    width = max(2, image.width // 250)
    rows, pets = [], []

    for number, (name, conf, xy) in enumerate(found, 1):
        row = {"#": number, "YOLO object": name, "YOLO confidence": f"{conf:.0%}",
               "Classifier": "not used", "Classifier score": "-"}
        if name in PETS and xy[2] > xy[0] and xy[3] > xy[1]:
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
