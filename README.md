# 🐾 Hybrid YOLO + Cat/Dog Classifier

YOLOv8n finds objects in a photo. Each cat or dog it finds is cropped and classified by a custom MobileNetV2-based model.

## 🧠 How It Works
1. Upload a photo
2. YOLOv8n detects objects
3. Cat and dog boxes are cropped and resized to 224 x 224
4. `model.h5` classifies each crop as cat or dog
5. Other objects are listed, but the classifier is not applied to them

## 📁 Files
| File | Description |
|---|---|
| `app.py` | Streamlit app |
| `model.h5` | Custom cat/dog classifier |
| `requirements.txt` | Python packages |
| `packages.txt` | System packages for deployment |

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
YOLO weights (`yolov8n.pt`) download automatically on first run.

## ⚠️ Limitations
- The classifier's test accuracy has not been reported. A confidence score on one image is not accuracy.
- Classifier scores below 80% are shown as unsure
- In a test on one white fluffy dog photo, the result was unsure
- The classifier knows only cats and dogs
- Cats and dogs that YOLO misses are not classified

## 👤 Author
[gojurravitejaravi-oss](https://github.com/gojurravitejaravi-oss)
