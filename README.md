<div align="center">

# 🌿 Automated Plant Disease Detection

**Upload a leaf photo, get the disease, confidence and a heatmap.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test_accuracy-93.3%25-2E7D32)

[![Open the live app](https://img.shields.io/badge/🚀_Open_the_live_app-2E7D32?style=for-the-badge)](https://automated-plant-disease-detection-uelxs65xe2amywynutrqj4.streamlit.app/)

[Features](#-features) • [Screenshots](#-screenshots) • [Results](#-results) • [Run locally](#-run-locally)

</div>

---

## 📸 Screenshots
| App | Grad-CAM |
|---|---|
| ![App](screenshots/app.png) | ![Grad-CAM](screenshots/gradcam.png) |

<details>
<summary><b>Confusion matrix</b></summary>

![Confusion matrix](screenshots/confusion_matrix.png)
</details>

## 🔄 How it works
```mermaid
flowchart LR
    A[Leaf photo] --> B[Resize to 224x224] --> C[EfficientNetB0]
    C --> D[Disease and confidence]
    C --> E[Grad-CAM heatmap]
    D --> F[Suggested action]
```

## ✨ Features
- Predicts one of 15 classes from an uploaded leaf photo
- Shows the confidence score and the next two possibilities
- Grad-CAM heatmap showing where the model looked
- Suggested action for each result
- Color-coded results: green (healthy), red (disease), yellow (confidence below 80%)

## 🗂️ Dataset
[PlantVillage (emmarex/plantdisease)](https://www.kaggle.com/datasets/emmarex/plantdisease), 20,638 images used, 15 classes.

| Split | Images |
|---|---|
| Train | 16,504 |
| Validation | 2,058 |
| Test | 2,076 |

## 🧠 Approach
1. Resize images to 224×224 and split 80/10/10
2. Augment training images (flip, rotation, zoom, brightness)
3. Handle class imbalance with class weights
4. Train a baseline CNN
5. Train EfficientNetB0 (ImageNet weights), then fine-tune the last 30 layers
6. Evaluate on the test set and explain predictions with Grad-CAM

## 📊 Results
| Model | Test accuracy | Macro F1 |
|---|---|---|
| Baseline CNN | 75.4% | 0.736 |
| EfficientNetB0 (fine-tuned) | **93.3%** | **0.930** |

The weakest classes were Tomato Target Spot (precision 0.68) and Tomato Early Blight (recall 0.75).

## 📁 Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit application |
| `plant_disease_detection.ipynb` | Data preparation, training and evaluation |
| `efficientnet_plant.keras` | Trained model |
| `class_names.json` | Class labels |
| `requirements.txt` | Dependencies |
| `.streamlit/config.toml` | App theme |

## 💻 Run locally
Use Python 3.13.

```bash
git clone https://github.com/Aman-tech730/Automated-Plant-Disease-Detection.git
cd Automated-Plant-Disease-Detection
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Limitations
- The photos have plain backgrounds, so accuracy on real field photos may be lower.
- Some leaves appear in more than one photo, so the random split may make test scores optimistic.
- The model knows only these 15 classes and will still guess for any other image.
- This is a screening aid, not a diagnosis. Confirm with an agriculture expert before spraying.

## 🛠️ Tech stack
Python, TensorFlow, Keras, EfficientNetB0, Streamlit, Matplotlib

## 👤 Author
Aman Verma

## 📄 License
See [LICENSE](LICENSE).
