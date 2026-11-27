import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB2
from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Dropout,
    BatchNormalization,
    Conv2D,
    Multiply,
    Reshape,
    Concatenate,
    Lambda,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers.legacy import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
)

# ============================================================
# END-SEMESTER EXPERIMENT
# EfficientNetB2 + CBAM
# ============================================================

print("[INFO] TensorFlow version:", tf.__version__)

# GPU setup
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[INFO] GPU enabled. Found {len(gpus)} GPU(s).")
    except RuntimeError as e:
        print("[WARNING]", e)
else:
    print("[WARNING] No GPU found.")

# ============================================================
# CONFIG
# ============================================================

DATASET_PATH = "dataset"

# EfficientNetB2 default resolution is 260x260.
IMG_SIZE = (260, 260)

BATCH_SIZE = 32
EPOCHS = 35

HEAD_LR = 1e-3
FINETUNE_LR = 1e-5

SEED = 42

MODEL_NAME = "brain_tumor_efficientnetb2_cbam.keras"
BEST_MODEL_NAME = "brain_tumor_efficientnetb2_cbam_best.keras"

CLASSES_OF_INTEREST = [
    "glioma_tumor",
    "meningioma_tumor",
    "pituitary_tumor",
]

CLASS_NAMES = sorted(CLASSES_OF_INTEREST)

# ============================================================
# DATA LOADING
# ============================================================

def load_and_filter_data(data_dir):
    print(f"[STATUS] Scanning: {data_dir}")

    filepaths = []
    labels = []

    for root, _, files in os.walk(data_dir):
        folder_name = os.path.basename(root)

        if folder_name in CLASSES_OF_INTEREST:
            for file in files:
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    filepaths.append(os.path.join(root, file))
                    labels.append(folder_name)

    df = pd.DataFrame({
        "filepath": filepaths,
        "label": labels
    })

    if len(df) == 0:
        raise RuntimeError(
            "No images found. Check DATASET_PATH and folder names."
        )

    print("[SUCCESS] Dataset loaded:", len(df), "images")
    print(df["label"].value_counts())

    return df


# ============================================================
# CBAM
# ============================================================

class CBAM(tf.keras.layers.Layer):
    """
    Convolutional Block Attention Module.

    The layer applies:
      1. Channel attention
      2. Spatial attention

    to the final convolutional feature map.
    """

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
        hidden_units = max(channels // self.reduction_ratio, 1)

        # Shared MLP for channel attention.
        self.channel_mlp_1 = Dense(
            hidden_units,
            activation="relu",
            name="channel_mlp_1",
        )

        self.channel_mlp_2 = Dense(
            channels,
            activation=None,
            name="channel_mlp_2",
        )

        # Spatial attention receives:
        # mean-pooled map + max-pooled map.
        self.spatial_conv = Conv2D(
            filters=1,
            kernel_size=self.spatial_kernel_size,
            padding="same",
            activation="sigmoid",
            name="spatial_attention_conv",
        )

        super().build(input_shape)

    def call(self, inputs):

        # ----------------------------------------------------
        # 1. CHANNEL ATTENTION
        # ----------------------------------------------------

        avg_pool = tf.reduce_mean(
            inputs,
            axis=[1, 2],
            keepdims=False,
        )

        max_pool = tf.reduce_max(
            inputs,
            axis=[1, 2],
            keepdims=False,
        )

        avg_out = self.channel_mlp_2(
            self.channel_mlp_1(avg_pool)
        )

        max_out = self.channel_mlp_2(
            self.channel_mlp_1(max_pool)
        )

        channel_attention = tf.nn.sigmoid(
            avg_out + max_out
        )

        channel_attention = tf.reshape(
            channel_attention,
            [
                tf.shape(inputs)[0],
                1,
                1,
                tf.shape(inputs)[-1],
            ],
        )

        x = inputs * channel_attention

        # ----------------------------------------------------
        # 2. SPATIAL ATTENTION
        # ----------------------------------------------------

        avg_spatial = tf.reduce_mean(
            x,
            axis=-1,
            keepdims=True,
        )

        max_spatial = tf.reduce_max(
            x,
            axis=-1,
            keepdims=True,
        )

        spatial_descriptor = tf.concat(
            [
                avg_spatial,
                max_spatial,
            ],
            axis=-1,
        )

        spatial_attention = self.spatial_conv(
            spatial_descriptor
        )

        x = x * spatial_attention

        return x


# ============================================================
# MODEL
# ============================================================

def build_model(num_classes):

    print("[STATUS] Loading EfficientNetB2...")

    base_model = EfficientNetB2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )

    # Phase 1: frozen backbone.
    base_model.trainable = False

    x = base_model.output

    # New end-sem contribution.
    x = CBAM(
        reduction_ratio=8,
        spatial_kernel_size=7,
        name="cbam",
    )(x)

    x = GlobalAveragePooling2D(name="gap")(x)

    x = BatchNormalization(name="head_bn")(x)

    x = Dense(
        512,
        activation="relu",
        kernel_regularizer=l2(0.005),
        name="dense_512",
    )(x)

    x = Dropout(
        0.5,
        name="dropout_512",
    )(x)

    x = Dense(
        256,
        activation="relu",
        kernel_regularizer=l2(0.005),
        name="dense_256",
    )(x)

    x = Dropout(
        0.4,
        name="dropout_256",
    )(x)

    outputs = Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="classifier",
    )(x)

    model = Model(
        inputs=base_model.input,
        outputs=outputs,
        name="EfficientNetB2_CBAM",
    )

    return model, base_model


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Dataset
    # --------------------------------------------------------

    df = load_and_filter_data(DATASET_PATH)

    train_df, val_df = train_test_split(
        df,
        test_size=0.20,
        shuffle=True,
        random_state=SEED,
        stratify=df["label"],
    )

    print("
[INFO] Training images:", len(train_df))
    print("[INFO] Validation images:", len(val_df))

    # --------------------------------------------------------
    # 2. Generators
    # --------------------------------------------------------

    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
        # EfficientNet performs its own input rescaling.
        # Keep images in [0,255].
    )

    val_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow_from_dataframe(
        train_df,
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED,
    )

    val_generator = val_datagen.flow_from_dataframe(
        val_df,
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    # --------------------------------------------------------
    # 3. Build
    # --------------------------------------------------------

    model, base_model = build_model(
        num_classes=len(CLASS_NAMES)
    )

    # --------------------------------------------------------
    # 4. Phase 1: Frozen backbone
    # --------------------------------------------------------

    model.compile(
        optimizer=Adam(
            learning_rate=HEAD_LR
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=0.1
        ),
        metrics=["accuracy"],
    )

    callbacks = [
        ModelCheckpoint(
            BEST_MODEL_NAME,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print("
========================================")
    print("PHASE 1 — FROZEN EFFICIENTNETB2")
    print("========================================")

    history_head = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=8,
        callbacks=callbacks,
    )

    # --------------------------------------------------------
    # 5. Phase 2: Fine-tuning
    # --------------------------------------------------------

    print("
========================================")
    print("PHASE 2 — FINE-TUNING")
    print("========================================")

    base_model.trainable = True

    # Unfreeze only the final ~80 backbone layers.
    # This keeps training manageable while allowing
    # MRI-domain adaptation.
    for layer in base_model.layers[:-80]:
        layer.trainable = False

    # BatchNorm layers remain frozen for stable transfer learning.
    for layer in base_model.layers:
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    model.compile(
        optimizer=Adam(
            learning_rate=FINETUNE_LR
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=0.1
        ),
        metrics=["accuracy"],
    )

    history_finetune = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # --------------------------------------------------------
    # 6. Save best model
    # --------------------------------------------------------

    best_model = tf.keras.models.load_model(
        BEST_MODEL_NAME,
        custom_objects={
            "CBAM": CBAM
        },
    )

    best_model.save(MODEL_NAME)

    print(
        f"
[SAVED] {MODEL_NAME}"
    )

    # --------------------------------------------------------
    # 7. Evaluation
    # --------------------------------------------------------

    print("
========================================")
    print("VALIDATION EVALUATION")
    print("========================================")

    val_generator.reset()

    y_prob = best_model.predict(
        val_generator,
        verbose=1,
    )

    y_pred = np.argmax(
        y_prob,
        axis=1,
    )

    y_true = val_generator.classes

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    print(
        f"
Accuracy       : {accuracy * 100:.2f}%"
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

    print("
Classification Report:
")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            digits=4,
        )
    )

    # --------------------------------------------------------
    # 8. Confusion Matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )

    plt.title(
        "EfficientNetB2 + CBAM — Confusion Matrix"
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        "efficientnet_cbam_confusion_matrix.png",
        dpi=200,
    )

    plt.show()
    plt.close()

    # --------------------------------------------------------
    # 9. Save probabilities for ensemble
    # --------------------------------------------------------

    np.save(
        "efficientnet_cbam_val_probabilities.npy",
        y_prob,
    )

    np.save(
        "efficientnet_cbam_val_predictions.npy",
        y_pred,
    )

    np.save(
        "efficientnet_cbam_val_true.npy",
        y_true,
    )

    # Save exact validation order.
    val_df = val_df.reset_index(drop=True)

    val_df.to_csv(
        "efficientnet_cbam_val_index.csv",
        index=False,
    )

    print(
        "
[SAVED] efficientnet_cbam_val_probabilities.npy"
    )

    print(
        "[DONE] EfficientNetB2 + CBAM experiment complete."
    )


if __name__ == "__main__":
    main()
