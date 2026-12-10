import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
import numpy as np
import cv2
from PIL import Image
import pandas as pd
 
# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Brain Tumor Detection", layout="wide")
 
st.title("🧠 AI-Based Brain Tumor Detection System")
st.markdown("Upload an MRI image to classify tumor type using a CNN model.")
 
# -------------------------------------------------
# CLASS LABELS (MUST MATCH TRAINING ORDER)
# -------------------------------------------------
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
 
# -------------------------------------------------
# LOAD SAVEDMODEL FOR INFERENCE (CACHED)
# -------------------------------------------------
@st.cache_resource
def load_infer():
    model = tf.saved_model.load("model/brain_tumor_model")
    return model.signatures["serving_default"]
 
# -------------------------------------------------
# REBUILD KERAS MODEL + COPY WEIGHTS FROM SAVEDMODEL
# Variable names confirmed from debug.py:
#   sequential/conv2d/kernel:0       (3,3,3,32)
#   sequential/conv2d/bias:0         (32,)
#   sequential/conv2d_1/kernel:0     (3,3,32,64)
#   sequential/conv2d_1/bias:0       (64,)
#   sequential/conv2d_2/kernel:0     (3,3,64,128)
#   sequential/conv2d_2/bias:0       (128,)
#   sequential/dense/kernel:0        (86528,256)
#   sequential/dense/bias:0          (256,)
#   sequential/dense_1/kernel:0      (256,4)
#   sequential/dense_1/bias:0        (4,)
# -------------------------------------------------
@st.cache_resource
def load_keras_model_for_gradcam():
    try:
        # Step 1 — Rebuild exact architecture
        keras_model = Sequential([
            Conv2D(32,  (3,3), activation='relu', input_shape=(224, 224, 3)),
            MaxPooling2D(2, 2),
            Conv2D(64,  (3,3), activation='relu'),
            MaxPooling2D(2, 2),
            Conv2D(128, (3,3), activation='relu'),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(4, activation='softmax')
        ])
 
        # Step 2 — Dummy forward pass to initialise weights
        keras_model(np.zeros((1, 224, 224, 3), dtype=np.float32))
 
        # Step 3 — Build lookup from SavedModel variables
        saved = tf.saved_model.load("model/brain_tumor_model")
        saved_vars = {v.name: v for v in saved.variables}
 
        # Step 4 — Exact name mapping (confirmed from debug output)
        name_map = {
            "sequential/conv2d/kernel:0":    "conv2d/kernel:0",
            "sequential/conv2d/bias:0":      "conv2d/bias:0",
            "sequential/conv2d_1/kernel:0":  "conv2d_1/kernel:0",
            "sequential/conv2d_1/bias:0":    "conv2d_1/bias:0",
            "sequential/conv2d_2/kernel:0":  "conv2d_2/kernel:0",
            "sequential/conv2d_2/bias:0":    "conv2d_2/bias:0",
            "sequential/dense/kernel:0":     "dense/kernel:0",
            "sequential/dense/bias:0":       "dense/bias:0",
            "sequential/dense_1/kernel:0":   "dense_1/kernel:0",
            "sequential/dense_1/bias:0":     "dense_1/bias:0",
        }
 
        matched_count = 0
        for saved_name, keras_short in name_map.items():
            if saved_name in saved_vars:
                for var in keras_model.variables:
                    if var.name == keras_short:
                        var.assign(saved_vars[saved_name])
                        matched_count += 1
                        break
 
        return keras_model
 
    except Exception as e:
        st.warning(f"⚠️ Grad-CAM model build failed: {e}")
        return None
 
# -------------------------------------------------
# BUILD GRAD-CAM SUB-MODELS (CACHED)
# Last conv layer = conv2d_2  (128 filters)
# -------------------------------------------------
@st.cache_resource
def build_gradcam_model(_keras_model):
    if _keras_model is None:
        return None, None
    try:
        last_conv = "conv2d_2"
        conv_model = tf.keras.Model(
            inputs=_keras_model.inputs,
            outputs=_keras_model.get_layer(last_conv).output
        )
        remaining_layers = []
        found = False
        for layer in _keras_model.layers:
            if found:
                remaining_layers.append(layer)
            if layer.name == last_conv:
                found = True
        return conv_model, remaining_layers
    except Exception as e:
        st.warning(f"⚠️ Grad-CAM sub-model failed: {e}")
        return None, None
 
# -------------------------------------------------
# GRAD-CAM COMPUTE
# -------------------------------------------------
def compute_gradcam(input_tensor, conv_model, remaining_layers):
    with tf.GradientTape() as tape:
        conv_outputs = conv_model(input_tensor, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in remaining_layers:
            x = layer(x)
        predictions = x
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]
 
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()
    heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-8)
    return heatmap
 
# -------------------------------------------------
# OVERLAY HEATMAP ON IMAGE
# -------------------------------------------------
def overlay_heatmap(original_img_rgb, heatmap):
    h, w = original_img_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(original_img_rgb, 0.6, heatmap_colored, 0.4, 0)
    return heatmap_colored, superimposed
 
# -------------------------------------------------
# INITIALISE MODELS
# -------------------------------------------------
infer                        = load_infer()
keras_model                  = load_keras_model_for_gradcam()
conv_model, remaining_layers = build_gradcam_model(keras_model)
gradcam_available            = conv_model is not None
 
if not gradcam_available:
    st.error(
        "❌ Grad-CAM could not be initialised. "
        "Predictions still work. Check warnings above."
    )
 
# -------------------------------------------------
# FILE UPLOADER
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "📤 Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)
 
if uploaded_file is not None:
 
    # ── Preprocess ───────────────────────────────────────────────────────────
    image   = Image.open(uploaded_file)
    img_rgb = np.array(image)
 
    if len(img_rgb.shape) == 2:
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
    elif img_rgb.shape[2] == 4:
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)
 
    img_resized  = cv2.resize(img_rgb, (224, 224))
    img_norm     = img_resized / 255.0
    input_tensor = np.expand_dims(img_norm, axis=0).astype(np.float32)
 
    # ── Inference via SavedModel ──────────────────────────────────────────────
    with st.spinner("🔬 Analysing MRI using CNN model..."):
        output      = infer(tf.constant(input_tensor))
        predictions = list(output.values())[0].numpy()[0]
 
    predicted_class = class_names[np.argmax(predictions)]
    confidence      = np.max(predictions) * 100
 
    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    heatmap_colored = None
    superimposed    = None
 
    if gradcam_available:
        with st.spinner("🔥 Generating Grad-CAM heatmap..."):
            try:
                heatmap = compute_gradcam(
                    tf.constant(input_tensor), conv_model, remaining_layers
                )
                heatmap_colored, superimposed = overlay_heatmap(img_resized, heatmap)
            except Exception as e:
                st.warning(f"⚠️ Grad-CAM computation failed: {e}")
 
    # ── Prediction result ─────────────────────────────────────────────────────
    st.success(f"✅ Prediction: **{predicted_class.upper()}**")
    st.info(f"Confidence Score: **{confidence:.2f}%**")
 
    # ── Grad-CAM — 3 columns side by side ─────────────────────────────────────
    if heatmap_colored is not None and superimposed is not None:
        st.subheader("🔍 Grad-CAM Visualisation")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(img_resized,     caption="🖼️ Original MRI",     use_container_width=True)
        with c2:
            st.image(heatmap_colored, caption="🌡️ Grad-CAM Heatmap", use_container_width=True)
        with c3:
            st.image(superimposed,    caption="🔀 Overlay",           use_container_width=True)
        st.caption(
            "🔴 Red/Yellow = regions the model focused on  |  🔵 Blue = low attention"
        )
    else:
        st.subheader("🖼️ Uploaded Image")
        st.image(img_resized, caption="Uploaded MRI Scan", use_container_width=True)
 
    # ── Probability bar chart ──────────────────────────────────────────────────
    prob_df = pd.DataFrame({
        "Tumor Type": class_names,
        "Probability": predictions
    })
    st.subheader("📊 Prediction Probabilities")
    st.bar_chart(prob_df.set_index("Tumor Type"))
 
# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption("Developed using TensorFlow, CNN, OpenCV & Streamlit")
 