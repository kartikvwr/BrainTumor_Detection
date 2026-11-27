import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input

# ============================================================
# EXPORT RESNET50 PROBABILITIES ON THE EXACT SAME IMAGES
# USED BY THE EFFICIENTNETB2 + CBAM VALIDATION SET.
#
# This script intentionally uses the existing mid-sem model
# and does NOT retrain it.
# ============================================================

DATASET_PATH = "dataset"
MODEL_PATH = "brain_tumor_resnet50_v3.keras"

EFF_INDEX_PATH = "efficientnet_cbam_val_index.csv"

OUTPUT_PROB = "resnet50_val_probabilities.npy"
OUTPUT_PRED = "resnet50_val_predictions.npy"
OUTPUT_TRUE = "resnet50_val_true.npy"

IMG_SIZE = (224, 224)
BATCH_SIZE = 64

CLASS_NAMES = sorted([
    "glioma_tumor",
    "meningioma_tumor",
    "pituitary_tumor",
])


def load_resnet_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH}. "
            "Run your existing nwe.py first so the trained "
            "ResNet50 model is available."
        )

    print(f"[STATUS] Loading existing model: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    return model


def main():

    if not os.path.exists(EFF_INDEX_PATH):
        raise FileNotFoundError(
            f"Missing {EFF_INDEX_PATH}. "
            "Run endsem_effnet_cbam.py first."
        )

    val_df = pd.read_csv(EFF_INDEX_PATH)

    required = {"filepath", "label"}

    if not required.issubset(val_df.columns):
        raise RuntimeError(
            f"{EFF_INDEX_PATH} must contain columns: {required}"
        )

    print("[INFO] Exact paired validation images:", len(val_df))

    datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    generator = datagen.flow_from_dataframe(
        val_df,
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False,
    )

    model = load_resnet_model()

    generator.reset()

    probabilities = model.predict(
        generator,
        verbose=1,
    )

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    true_labels = generator.classes

    np.save(
        OUTPUT_PROB,
        probabilities,
    )

    np.save(
        OUTPUT_PRED,
        predictions,
    )

    np.save(
        OUTPUT_TRUE,
        true_labels,
    )

    print("\n[SAVED]")
    print(OUTPUT_PROB)
    print(OUTPUT_PRED)
    print(OUTPUT_TRUE)

    print("\n[INFO] ResNet50 accuracy on the paired validation set:")

    accuracy = np.mean(
        predictions == true_labels
    )

    print(f"{accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()
