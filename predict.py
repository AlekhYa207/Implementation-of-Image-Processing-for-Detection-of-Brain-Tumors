import cv2
import numpy as np
import tensorflow as tf

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

# Load exported SavedModel
loaded_model = tf.saved_model.load("model/brain_tumor_model")

# Get inference function
infer = loaded_model.signatures["serving_default"]

# Load and preprocess image
img = cv2.imread("sample_images/test3.jpg")
img = cv2.resize(img, (224, 224))
img = img / 255.0
img = np.expand_dims(img, axis=0).astype(np.float32)

# Run inference
output = infer(tf.constant(img))

# Extract prediction
predictions = list(output.values())[0].numpy()
predicted_class = class_names[np.argmax(predictions)]

print("Predicted Tumor Type:", predicted_class)
