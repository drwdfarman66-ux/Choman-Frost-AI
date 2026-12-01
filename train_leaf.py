import os
import tempfile
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = Path("apple_data")
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 5
SEED = 42

MODEL_OUT = Path("leaf_model.keras")
CLASSES_OUT = Path("leaf_classes.txt")


def _atomic_write_text(path: Path, text: str) -> None:
    target_dir = path.parent.resolve()
    fd, tmp_path = tempfile.mkstemp(dir=str(target_dir), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_path, str(path))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_save_keras(model: keras.Model, target_path: Path) -> None:
    target_dir = target_path.parent.resolve()
    fd, tmp_path = tempfile.mkstemp(dir=str(target_dir), suffix=".keras")
    os.close(fd)
    try:
        model.save(tmp_path)
        os.replace(tmp_path, str(target_path))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"فۆڵدەری داتا نەدۆزرایەوە: {DATA_DIR.resolve()}")

    train_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    val_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)
    if num_classes < 2:
        raise ValueError(f"پێویستە لانی کەم 2 پۆلی وێنە لە {DATA_DIR} هەبن؛ بینراو: {class_names}")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(500, seed=SEED).prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.1),
            layers.RandomBrightness(0.1),
        ],
        name="data_augmentation",
    )

    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = data_augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="apple_leaf_mobilenetv2")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
    )

    # قۆناغی دووەمی ڕاهێنان: کردنەوەی بەشی سەرەوەی مۆدێل بە نرخێکی زۆر هێواش
    base_model.trainable = True
    for layer in base_model.layers[:-25]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
    )

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\nValidation Accuracy: {val_acc * 100:.2f}% | Validation Loss: {val_loss:.4f}")

    _atomic_save_keras(model, MODEL_OUT)
    _atomic_write_text(CLASSES_OUT, "\n".join(class_names) + "\n")

    print("تەواو بوو! پۆلەکان:", class_names)


if __name__ == "__main__":
    main()