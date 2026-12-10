# Run this as a separate debug.py file in the SAME folder as app.py
import os
import tensorflow as tf

print(os.listdir("model/brain_tumor_model"))

saved = tf.saved_model.load("model/brain_tumor_model")
for v in saved.variables:
    print(v.name, v.shape)