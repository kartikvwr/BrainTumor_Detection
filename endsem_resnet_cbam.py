import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Dropout,
    BatchNormalization,
    Conv2D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

print("[INFO] TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")
strategy = (
    tf.distribute.MirroredStrategy()
    if len(gpus) > 1
    else tf.distribute.get_strategy()
)

print(f"[INFO] GPUs found: {len(gpus)}")
print(f"[INFO] Strategy replicas: {strategy.num_replicas_in_sync}")

# ============================================================
# CONFIG
# ============================================================

DATASET_ROOT = os.environ.get(
    "BT_DATASET_ROOT",
    "/kaggle/input/datasets/sartajbhuvaji/brain-tumor-classification-mri"
)

TRAIN_ROOT = os.path.join(
    DATASET_ROOT,
    "Training"
)

TEST_ROOT = os.path.join(
    DATASET_ROOT,
    "Testing"
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 128

HEAD_EPOCHS = 2
FINETUNE_EPOCHS = 15

HEAD_LR = 1e-3
FINETUNE_LR = 2e-5

SEED = 42

BEST_MODEL = "brain_tumor_resnet50_cbam_best.keras"
FINAL_MODEL = "brain_tumor_resnet50_cbam.keras"

CLASSES = [
    "glioma_tumor",
    "meningioma_tumor",
    "pituitary_tumor",
]

CLASS_NAMES = sorted(CLASSES)

# ============================================================
# DATA
# ============================================================

def load_classes(root):
    if not os.path.isdir(root):
        raise FileNotFoundError(root)

    paths = []
    labels = []

    for current_root, _, files in os.walk(root):

        folder = os.path.basename(current_root)

        if folder not in CLASSES:
            continue

        for file in files:

            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                paths.append(
                    os.path.join(current_root, file)
                )
                labels.append(folder)

    df = pd.DataFrame({
        "filepath": paths,
        "label": labels
    })

    print(
        f"[INFO] Loaded {len(df)} images from {root}"
    )

    print(
        df["label"].value_counts()
    )

    return df


# ============================================================
# CBAM
# ============================================================

class CBAM(tf.keras.layers.Layer):

    def __init__(
        self,
        reduction_ratio=8,
        spatial_kernel_size=7,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.reduction_ratio = reduction_ratio
        self.spatial_kernel_size = spatial_kernel_size

    def build(self, input_shape):

        channels = int(input_shape[-1])

        hidden = max(
            channels // self.reduction_ratio,
            1
        )

        self.mlp1 = Dense(
            hidden,
            activation="relu"
        )

        self.mlp2 = Dense(
            channels,
            activation=None
        )

        self.spatial = Conv2D(
            1,
            kernel_size=self.spatial_kernel_size,
            padding="same",
            activation="sigmoid"
        )

        super().build(input_shape)

    def call(self, x):

        # -------------------------
        # Channel attention
        # -------------------------

        avg_pool = tf.reduce_mean(
            x,
            axis=[1, 2]
        )

        max_pool = tf.reduce_max(
            x,
            axis=[1, 2]
        )

        channel = tf.nn.sigmoid(
            self.mlp2(self.mlp1(avg_pool))
            +
            self.mlp2(self.mlp1(max_pool))
        )

        channel = tf.reshape(
            channel,
            [
                tf.shape(x)[0],
                1,
                1,
                tf.shape(x)[-1]
            ]
        )

        x = x * channel

        # -------------------------
        # Spatial attention
        # -------------------------

        avg_spatial = tf.reduce_mean(
            x,
            axis=-1,
            keepdims=True
        )

        max_spatial = tf.reduce_max(
            x,
            axis=-1,
            keepdims=True
        )

        spatial_input = tf.concat(
            [
                avg_spatial,
                max_spatial
            ],
            axis=-1
        )

        spatial = self.spatial(
            spatial_input
        )

        return x * spatial


# ============================================================
# MODEL
# ============================================================

def build_model():

    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # Start frozen.
    base.trainable = False

    feature_map = base.output

    # IMPORTANT:
    # CBAM operates BEFORE GAP, preserving spatial information.
    feature_map = CBAM(
        reduction_ratio=8,
        spatial_kernel_size=7,
        name="cbam"
    )(feature_map)

    x = GlobalAveragePooling2D(
        name="gap"
    )(feature_map)

    x = BatchNormalization()(x)

    x = Dense(
        512,
        activation="relu",
        kernel_regularizer=l2(0.005)
    )(x)

    x = Dropout(0.5)(x)

    x = Dense(
        256,
        activation="relu",
        kernel_regularizer=l2(0.005)
    )(x)

    x = Dropout(0.4)(x)

    outputs = Dense(
        3,
        activation="softmax",
        dtype="float32"
    )(x)

    return Model(
        base.input,
        outputs,
        name="ResNet50_CBAM"
    ), base


# ============================================================
# MAIN
# ============================================================

def main():

    training = load_classes(
        TRAIN_ROOT
    )

    testing = load_classes(
        TEST_ROOT
    )

    # Development split from Training only.
    train_df, val_df = train_test_split(
        training,
        test_size=0.20,
        stratify=training["label"],
        random_state=SEED,
        shuffle=True
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    test_df = testing.reset_index(drop=True)

    val_df.to_csv(
        "resnet_cbam_val_index.csv",
        index=False
    )

    test_df.to_csv(
        "resnet_cbam_locked_test_index.csv",
        index=False
    )

    train_aug = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest"
    )

    plain = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_gen = train_aug.flow_from_dataframe(
        train_df,
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=True,
        seed=SEED
    )

    val_gen = plain.flow_from_dataframe(
        val_df,
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False
    )

    with strategy.scope():

        model, base = build_model()

        model.compile(
            optimizer=Adam(
                learning_rate=HEAD_LR
            ),
            loss=tf.keras.losses.CategoricalCrossentropy(
                label_smoothing=0.1
            ),
            metrics=["accuracy"]
        )

    callbacks = [
        ModelCheckpoint(
            BEST_MODEL,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            mode="max",
            restore_best_weights=True,
            verbose=1
        )
    ]

    # --------------------------------------------------------
    # PHASE 1
    # --------------------------------------------------------

    print(
        "\n========================================"
    )
    print(
        "PHASE 1 — FROZEN RESNET50 + CBAM"
    )
    print(
        "========================================"
    )

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=HEAD_EPOCHS,
        callbacks=callbacks
    )

    # --------------------------------------------------------
    # PHASE 2
    # --------------------------------------------------------

    print(
        "\n========================================"
    )
    print(
        "PHASE 2 — RESNET50 FINE-TUNING + CBAM"
    )
    print(
        "========================================"
    )

    base.trainable = True

    for layer in base.layers[:-100]:
        layer.trainable = False

    # Preserve stable BatchNorm behavior.
    for layer in base.layers:
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    with strategy.scope():

        model.compile(
            optimizer=Adam(
                learning_rate=FINETUNE_LR
            ),
            loss=tf.keras.losses.CategoricalCrossentropy(
                label_smoothing=0.1
            ),
            metrics=["accuracy"]
        )

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=FINETUNE_EPOCHS,
        callbacks=callbacks
    )

    # --------------------------------------------------------
    # EVALUATE DEVELOPMENT VALIDATION
    # --------------------------------------------------------

    best = tf.keras.models.load_model(
        BEST_MODEL,
        custom_objects={
            "CBAM": CBAM
        }
    )

    best.save(
        FINAL_MODEL
    )

    val_gen.reset()

    prob = best.predict(
        val_gen,
        verbose=1
    )

    pred = np.argmax(
        prob,
        axis=1
    )

    true = val_gen.classes

    acc = accuracy_score(
        true,
        pred
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            true,
            pred,
            average="macro",
            zero_division=0
        )
    )

    print(
        "\n========================================"
    )
    print(
        "RESNET50 + CBAM RESULTS"
    )
    print(
        "========================================"
    )

    print(
        f"Accuracy       : {acc * 100:.2f}%"
    )

    print(
        f"Macro Precision: {precision * 100:.2f}%"
    )

    print(
        f"Macro Recall   : {recall * 100:.2f}%"
    )

    print(
        f"Macro F1       : {f1 * 100:.2f}%"
    )

    print(
        "\nClassification Report:\n"
    )

    print(
        classification_report(
            true,
            pred,
            target_names=CLASS_NAMES,
            digits=4
        )
    )

    cm = confusion_matrix(
        true,
        pred
    )

    plt.figure(
        figsize=(7, 6)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title(
        "ResNet50 + CBAM"
    )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

    plt.tight_layout()

    plt.savefig(
        "resnet_cbam_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # Save probabilities for later paired analysis.
    np.save(
        "resnet_cbam_val_probabilities.npy",
        prob
    )

    np.save(
        "resnet_cbam_val_predictions.npy",
        pred
    )

    np.save(
        "resnet_cbam_val_true.npy",
        true
    )

    print(
        "\n[DONE] ResNet50 + CBAM experiment complete."
    )


if __name__ == "__main__":
    main()
