# 🐾 Hybrid YOLO + Cat/Dog Classifier

YOLOv8n finds objects in a photo. Each cat or dog it finds is cropped and checked by a custom MobileNetV2-based classifier.

🔗 **Live Demo:** https://hybrid-yolo-custom-model-akyivkkglrvysxsnub2gjd.streamlit.app/

## ✨ Features
- Upload a photo and see detected objects
- Second-stage cat/dog check on each pet found
- Classifier scores below 80% are shown as "Unsure"
- Lightweight: runs both models with ONNX Runtime on CPU

## 🧠 How It Works
```mermaid
flowchart LR
    A[Photo] --> B[YOLOv8n] --> C{Cat or dog?}
    C -- Yes --> D[Crop to 224x224] --> E[Custom classifier]
    C -- No --> F[List object only]
```

## 📊 Results
Tested on 1,399 labelled photos from [Dog-Cat-Classifier](https://github.com/ardamavi/Dog-Cat-Classifier). [Full report](yolo_test_results.pdf)

| Measure | Cats | Dogs | All |
|---|---|---|---|
| YOLO found a cat or dog | 92.3% | 86.4% | 89.3% |
| YOLO label correct (when found) | 97.8% | 96.4% | 97.1% |
| Custom classifier correct on crop | 99.4% | 90.9% | 95.3% |
| Correct when classifier score is 80%+ | 99.8% | 96.0% | 98.1% |
| Sure and correct, of all photos | 91.1% | 72.1% | 81.6% |

Overlap with the classifier's training data is unknown, so treat these as indicative.

## 🛠️ Tech Stack
Python · Streamlit · ONNX Runtime · YOLOv8n · NumPy · Pillow
(The classifier was built with Keras and converted to ONNX.)

## 📁 Files
| File | Description |
|---|---|
| `app.py` | Streamlit app |
| `classifier.onnx` | Custom cat/dog classifier |
| `yolov8n.onnx` | YOLOv8n detector |
| `requirements.txt` | Dependencies |
| `yolo_test_results.pdf` | Test report |

## 🚀 Run Locally
```bash
git clone https://github.com/gojurravitejaravi-oss/Hybrid-YOLO-Custom-Model.git
cd Hybrid-YOLO-Custom-Model
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Limitations
- The classifier knows only cats and dogs
- Weaker on dogs than cats
- On this test, YOLO's own label was slightly more accurate than the custom classifier
- Pets that YOLO misses are not classified

## 📜 Credits
YOLOv8n by [Ultralytics](https://github.com/ultralytics/ultralytics), licensed AGPL-3.0.

## 👤 Author
[gojurravitejaravi-oss](https://github.com/gojurravitejaravi-oss)
