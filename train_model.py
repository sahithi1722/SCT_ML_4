from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = Path("data/leapGestRecog")
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 12

paths = list(DATA_DIR.rglob("*.png"))

if not paths:
    raise FileNotFoundError("No PNG images found in data/leapGestRecog")

labels = [p.parent.name for p in paths]
classes = sorted(set(labels))
class_to_id = {name: i for i, name in enumerate(classes)}
y = np.array([class_to_id[label] for label in labels])
paths = np.array([str(p) for p in paths])

print("Images:", len(paths))
print("Gesture classes:", classes)

X_train, X_test, y_train, y_test = train_test_split(
    paths, y, test_size=0.2, random_state=42, stratify=y
)

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_png(image, channels=1)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_ds = train_ds.shuffle(5000).map(
    load_image, num_parallel_calls=tf.data.AUTOTUNE
).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))
test_ds = test_ds.map(
    load_image, num_parallel_calls=tf.data.AUTOTUNE
).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(classes), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
]

print("Training started...")
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save("hand_gesture_model.keras")

with open("class_names.json", "w") as f:
    json.dump(classes, f, indent=4)

loss, accuracy = model.evaluate(test_ds)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

predictions = np.argmax(model.predict(test_ds), axis=1)
print(classification_report(y_test, predictions, target_names=classes))

cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes,
            yticklabels=classes, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Hand Gesture Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training History")
plt.legend()
plt.tight_layout()
plt.savefig("training_history.png")
plt.close()

print("PROJECT COMPLETED SUCCESSFULLY!")
