import json
import numpy as np
import tensorflow as tf
import sys

model = tf.keras.models.load_model("hand_gesture_model.keras")

with open("class_names.json") as f:
    classes = json.load(f)

if len(sys.argv) < 2:
    print("Usage: python predict.py path_to_image.png")
    sys.exit(1)

img = tf.keras.utils.load_img(
    sys.argv[1], color_mode="grayscale", target_size=(128, 128)
)
arr = tf.keras.utils.img_to_array(img) / 255.0
arr = np.expand_dims(arr, axis=0)

prediction = model.predict(arr, verbose=0)[0]
index = np.argmax(prediction)

print("Predicted Gesture:", classes[index])
print("Confidence:", f"{prediction[index] * 100:.2f}%")
