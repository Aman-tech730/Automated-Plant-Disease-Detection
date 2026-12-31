🌿 Automated Plant Disease Detection

Upload a leaf photo, get the disease, confidence and a heatmap.

Show Image Show Image Show Image Show Image

Open the live app

Features • Screenshots • Results • Run locally
📸 Screenshots
App	Grad-CAM
App	Grad-CAM
Confusion matrix
🔄 How it works
Leaf photo
Resize to 224x224
EfficientNetB0
Disease and confidence
Grad-CAM heatmap
Suggested action
✨ Features
Predicts one of 15 classes from an uploaded leaf photo
Shows the confidence score and the next two possibilities
Grad-CAM heatmap showing where the model looked
Suggested action for each result
Color-coded results: green (healthy), red (disease), yellow (confidence below 80%)
🗂️ Dataset

PlantVillage (emmarex/plantdisease), 20,638 images used, 15 classes.

Split	Images
Train	16,504
Validation	2,058
Test	2,076
🧠 Approach
Resize images to 224×224 and split 80/10/10
Augment training images (flip, rotation, zoom, brightness)
Handle class imbalance with class weights
Train a baseline CNN
Train EfficientNetB0 (ImageNet weights), then fine-tune the last 30 layers
Evaluate on the test set and explain predictions with Grad-CAM
📊 Results
Model	Test accuracy	Macro F1
Baseline CNN	75.4%	0.736
EfficientNetB0 (fine-tuned)	93.3%	0.930

The weakest classes were Tomato Target Spot (precision 0.68) and Tomato Early Blight (recall 0.75).

📁 Project structure
File	Purpose
app.py	Streamlit application
plant_disease_detection.ipynb	Data preparation, training and evaluation
efficientnet_plant.keras	Trained model
class_names.json	Class labels
requirements.txt	Dependencies
.streamlit/config.toml	App theme
💻 Run locally

Use Python 3.13.

bash
git clone https://github.com/Aman-tech730/Automated-Plant-Disease-Detection.git
cd Automated-Plant-Disease-Detection
pip install -r requirements.txt
streamlit run app.py
⚠️ Limitations
The photos have plain backgrounds, so accuracy on real field photos may be lower.
Some leaves appear in more than one photo, so the random split may make test scores optimistic.
The model knows only these 15 classes and will still guess for any other image.
This is a screening aid, not a diagnosis. Confirm with an agriculture expert before spraying.
🛠️ Tech stack

Python, TensorFlow, Keras, EfficientNetB0, Streamlit, Matplotlib

👤 Author

Aman Verma

📄 License

See LICENSE.
