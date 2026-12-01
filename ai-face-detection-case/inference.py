import os
import random
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from model import CNNClassifier

# Load the trained model
clf = CNNClassifier()
model = clf.model

# Configure dataset path and image size
DATASET_DIR = "dataset"
IMG_SIZE = (224, 224)

# Dataset folders
classes = ["fake", "real"]

# Pick a random image from dataset
chosen_class = random.choice(classes)
folder_path = os.path.join(DATASET_DIR, chosen_class)

# Filter only supported image file types
image_files = [
    f for f in os.listdir(folder_path)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

file_name = random.choice(image_files)
img_path = os.path.join(folder_path, file_name)

print(f"[INFO] Selected image: {img_path}")
print(f"[INFO] True label: {chosen_class.upper()}")

# Load and preprocess the image
img = image.load_img(img_path, target_size=IMG_SIZE)
img_array = image.img_to_array(img)

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Normalize to match the model’s Rescaling
img_array = img_array / 255.0

# Make prediction
pred = model.predict(img_array)[0][0]
pred_label = "REAL" if pred > 0.5 else "FAKE"
confidence = pred if pred > 0.5 else (1 - pred)

print(f"\nPrediction: {pred_label}")
print(f"Confidence: {confidence:.4f}")

# Display the image with prediction label
plt.imshow(img)
plt.title(f"PRED: {pred_label} (conf={confidence:.2f})")
plt.axis("off")
plt.show()