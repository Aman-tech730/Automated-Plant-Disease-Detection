import json
import time

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# class name: (display name, suggested action)
ADVICE = {
    "Pepper__bell___Bacterial_spot": ("Pepper: bacterial spot",
        "Remove infected leaves, avoid overhead watering and ask about a copper-based spray."),
    "Pepper__bell___healthy": ("Pepper: healthy", "No action needed. Keep checking the plants."),
    "Potato___Early_blight": ("Potato: early blight",
        "Remove affected leaves, rotate crops and ask about a suitable fungicide."),
    "Potato___Late_blight": ("Potato: late blight",
        "Act quickly: this spreads fast. Destroy infected plants and get expert advice today."),
    "Potato___healthy": ("Potato: healthy", "No action needed. Keep checking the plants."),
    "Tomato_Bacterial_spot": ("Tomato: bacterial spot",
        "Remove infected leaves, keep foliage dry and ask about a copper-based spray."),
    "Tomato_Early_blight": ("Tomato: early blight",
        "Remove lower infected leaves, mulch the soil and ask about a suitable fungicide."),
    "Tomato_Late_blight": ("Tomato: late blight",
        "Act quickly: this spreads fast. Destroy infected plants and get expert advice today."),
    "Tomato_Leaf_Mold": ("Tomato: leaf mold",
        "Improve air flow, reduce humidity and ask about a suitable fungicide."),
    "Tomato_Septoria_leaf_spot": ("Tomato: Septoria leaf spot",
        "Remove infected leaves, avoid wetting foliage and ask about a suitable fungicide."),
    "Tomato_Spider_mites_Two_spotted_spider_mite": ("Tomato: spider mites",
        "This is a pest, not a fungus. Wash leaf undersides and ask about insecticidal soap or a miticide."),
    "Tomato__Target_Spot": ("Tomato: target spot",
        "Remove infected leaves, improve air flow and ask about a suitable fungicide."),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": ("Tomato: yellow leaf curl virus",
        "Remove infected plants and control whiteflies, which spread the virus."),
    "Tomato__Tomato_mosaic_virus": ("Tomato: mosaic virus",
        "There is no cure. Remove infected plants and wash hands and tools."),
    "Tomato_healthy": ("Tomato: healthy", "No action needed. Keep checking the plants."),
}


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("efficientnet_plant.keras")
    with open("class_names.json") as f:
        names = json.load(f)
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    return model, base, names


def predict(img, model, base):
    x = np.array(img.resize((224, 224), Image.BILINEAR), dtype="float32")[None]
    with tf.GradientTape() as tape:
        conv = base(x, training=False)
        tape.watch(conv)
        out = conv
        for layer in model.layers[-3:]:
            out = layer(out, training=False)
        idx = int(tf.argmax(out[0]))
        score = out[:, idx]
    weights = tf.reduce_mean(tape.gradient(score, conv), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (224, 224)).numpy()[..., 0]
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    overlay = np.uint8(0.6 * x[0] + 0.4 * heat)
    return out[0].numpy(), overlay


st.set_page_config(page_title="Leaf disease check", page_icon="🌿")
st.title(":green[Leaf disease check]")
st.write("Upload a clear photo of one tomato, potato or bell pepper leaf.")

model, base, names = load_model()
file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    start = time.time()
    probs, overlay = predict(img, model, base)
    seconds = time.time() - start

    top = probs.argsort()[::-1][:3]
    label, action = ADVICE[names[top[0]]]
    confidence = float(probs[top[0]])

    left, right = st.columns(2)
    left.image(img.resize((224, 224)), caption="Your photo")
    right.image(overlay, caption="Where the model looked")

    st.subheader(label)
    st.metric("Confidence", f"{confidence:.1%}")
    if confidence < 0.80:  # yellow
        st.warning("The model is not sure. Try a clearer photo or ask an expert. " + action)
    elif names[top[0]].endswith("healthy"):  # green
        st.success(action)
    else:  # red
        st.error(action)

    st.write("Other possibilities")
    for i in top[1:]:
        st.write(f"{ADVICE[names[i]][0]}: {probs[i]:.1%}")

    st.caption(f"Prediction time: {seconds:.2f} s. This is a screening aid, "
               "not a diagnosis. Confirm with an agriculture expert before spraying.")
