# ============================================================
# CONSISTENT CROP DAMAGE CLASSIFICATION
# EFFICIENTNET-B0 + CBAM
# ============================================================

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0


# ============================================================
# SETTINGS
# ============================================================

TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 64


# ============================================================
# PHASE 3 - DATASET PREPARATION
# ============================================================

print("\nLoading dataset...")

train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=42,
    label_mode="binary"
)

val_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=42,
    label_mode="binary"
)

test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="binary"
)

print("Classes:", train_data.class_names)


# ============================================================
# PHASE 4 - IMAGE AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.05)
])

train_data = train_data.map(
    lambda x, y: (
        data_augmentation(x, training=True),
        y
    ),
    num_parallel_calls=tf.data.AUTOTUNE
)

train_data = train_data.prefetch(tf.data.AUTOTUNE)
val_data = val_data.prefetch(tf.data.AUTOTUNE)
test_data = test_data.prefetch(tf.data.AUTOTUNE)


# ============================================================
# CBAM - CUSTOM SERIALIZABLE LAYERS
# ============================================================

@tf.keras.utils.register_keras_serializable()
class ChannelAverage(layers.Layer):

    def call(self, inputs):
        return tf.reduce_mean(
            inputs,
            axis=-1,
            keepdims=True
        )


@tf.keras.utils.register_keras_serializable()
class ChannelMaximum(layers.Layer):

    def call(self, inputs):
        return tf.reduce_max(
            inputs,
            axis=-1,
            keepdims=True
        )


# ============================================================
# CBAM BLOCK
# ============================================================

def cbam_block(x, ratio=8):

    channels = x.shape[-1]

    # --------------------------------------------------------
    # CHANNEL ATTENTION
    # --------------------------------------------------------

    avg_pool = layers.GlobalAveragePooling2D(
        keepdims=True
    )(x)

    max_pool = layers.GlobalMaxPooling2D(
        keepdims=True
    )(x)

    shared_dense = layers.Dense(
        channels // ratio,
        activation="relu"
    )

    avg_attention = shared_dense(avg_pool)

    max_attention = shared_dense(max_pool)

    channel_attention = layers.Add()([
        avg_attention,
        max_attention
    ])

    channel_attention = layers.Dense(
        channels,
        activation="sigmoid"
    )(channel_attention)

    x = layers.Multiply()([
        x,
        channel_attention
    ])


    # --------------------------------------------------------
    # SPATIAL ATTENTION
    # --------------------------------------------------------

    avg_spatial = ChannelAverage()(x)

    max_spatial = ChannelMaximum()(x)

    spatial = layers.Concatenate()([
        avg_spatial,
        max_spatial
    ])

    spatial_attention = layers.Conv2D(
        filters=1,
        kernel_size=7,
        padding="same",
        activation="sigmoid"
    )(spatial)

    x = layers.Multiply()([
        x,
        spatial_attention
    ])

    return x


# ============================================================
# PHASE 5 - EFFICIENTNET-B0
# ============================================================

print("\nLoading EfficientNet-B0...")

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False


# ============================================================
# BUILD MODEL
# ============================================================

inputs = layers.Input(
    shape=(224, 224, 3)
)

x = base_model(
    inputs,
    training=False
)

x = cbam_block(x)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs
)


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# TRAINING
# ============================================================

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=1,
    restore_best_weights=True
)

print("\n======================================")
print("STARTING TRAINING")
print("======================================")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=3,
    callbacks=[early_stop]
)


# ============================================================
# TEST
# ============================================================

print("\nEvaluating test dataset...")

test_loss, test_accuracy = model.evaluate(
    test_data
)


# ============================================================
# RESULTS
# ============================================================

print("\n======================================")
print("TEST RESULTS")
print("======================================")

print(
    "Test Loss:",
    test_loss
)

print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)


# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving model...")

model.save(
    "crop_damage_model.keras"
)

print("\n======================================")
print("MODEL SAVED SUCCESSFULLY")
print("======================================")

print("File: crop_damage_model.keras")
print("\nTraining completed.")
