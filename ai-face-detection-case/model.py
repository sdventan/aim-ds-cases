import os
import tensorflow as tf
from tensorflow.keras import layers, models


class CNNClassifier:
    """
    Simple CNN image classifier with build, fit, predict, save, and load methods.
    Automatically loads an existing saved model if found.
    """

    def __init__(self, model_path="saved_model/cnn_model.h5", input_shape=(224, 224, 3)):
        # set model storage path
        self.model_path = model_path

        # set input image shape
        self.input_shape = input_shape

        # initialize model object
        self.model = None

        # check if a saved model exists
        if os.path.exists(self.model_path):
            print(f"[INFO] Loading model from {self.model_path}")
            self.model = tf.keras.models.load_model(self.model_path)
        else:
            print("[INFO] No saved model found — building new model")
            self.build_model()

    def build_model(self):
        # define data augmentation layers
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])

        # build CNN architecture
        model = models.Sequential([
            data_augmentation,                              # apply random augmentations
            layers.Rescaling(1.0 / 255, input_shape=self.input_shape),  # normalize pixels

            # first conv block
            layers.Conv2D(32, 3, activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            # second conv block
            layers.Conv2D(64, 3, activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            # third conv block
            layers.Conv2D(128, 3, activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            # flatten and fully connected layers
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),

            # output layer
            layers.Dense(1, activation="sigmoid")
        ])

        # compile the model
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        # store model inside the class
        self.model = model
        return model

    def fit(self, train_ds, val_data, epochs=20, callbacks=None):
        # ensure model exists
        if self.model is None:
            raise ValueError("Model not built or loaded.")

        # train the model
        history = self.model.fit(
            train_ds,
            validation_data=val_data,
            epochs=epochs,
            callbacks=callbacks
        )
        return history

    def predict(self, X):
        # ensure model exists
        if self.model is None:
            raise ValueError("Model not built or loaded.")

        # run forward pass
        preds = self.model.predict(X)
        return preds

    def save(self):
        # ensure there is a model to save
        if self.model is None:
            raise ValueError("No model to save.")

        # create folder if needed
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

        # save model to disk
        self.model.save(self.model_path)
        print(f"[INFO] Model saved → {self.model_path}")

    def load(self):
        # check if file exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"No saved model found at {self.model_path}")

        # load model from file
        self.model = tf.keras.models.load_model(self.model_path)
        print(f"[INFO] Model loaded → {self.model_path}")

        return self.model