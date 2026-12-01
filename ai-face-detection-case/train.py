import numpy as np
import tensorflow as tf
from model import CNNClassifier
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Configure dataset folder and image parameters
data_dir = "dataset"
img_size = (224, 224)
batch_size = 32

# Load dataset with 80/20 train-validation split
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="binary",
    validation_split=0.2,
    subset="training",
    seed=42
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="binary",
    validation_split=0.2,
    subset="validation",
    seed=42
)

# Prefetch for faster loading
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# Convert validation set to NumPy arrays
X_val_list = []
y_val_list = []

for images, labels in val_ds:
    X_val_list.append(images.numpy())
    y_val_list.append(labels.numpy())

X_val = np.concatenate(X_val_list, axis=0)
y_val = np.concatenate(y_val_list, axis=0)

# Balance the validation set (equal FAKE and REAL)
idx_0 = np.where(y_val == 0)[0]
idx_1 = np.where(y_val == 1)[0]

n = min(len(idx_0), len(idx_1))
np.random.seed(42)

idx_0_bal = np.random.choice(idx_0, n, replace=False)
idx_1_bal = np.random.choice(idx_1, n, replace=False)

balanced_idx = np.concatenate([idx_0_bal, idx_1_bal])
np.random.shuffle(balanced_idx)

X_val_bal = X_val[balanced_idx]
y_val_bal = y_val[balanced_idx]

# Print balance information
unique, counts = np.unique(y_val_bal, return_counts=True)
print("Balanced validation set:", dict(zip(unique, counts)))

# Initialize the CNN classifier
clf = CNNClassifier()

# Configure training callbacks
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    verbose=1
)

# Train the model
history = clf.fit(
    train_ds,
    val_data=(X_val_bal, y_val_bal),
    epochs=20,
    callbacks=[early_stop, reduce_lr]
)

# Save the trained model
clf.save()