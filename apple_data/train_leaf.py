import os
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = Path("apple_data")
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 8

if not DATA_DIR.exists():
    raise FileNotFoundError("فۆڵدەری apple_data نەدۆزرایەوە لەناو فۆڵدەری پڕۆژەکەدا.")

# خوێندنەوەی داتای ڕاهێنان و تاقیکردنەوە (٨٠٪ ڕاهێنان، ٢٠٪ تاقیکردنەوە)
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
num_classes = len(class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# دروستکردنی مۆدێلی CNN سادە و خێرا
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
])

model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    data_augmentation,
    layers.Rescaling(1.0 / 255),
    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
)

if "val_accuracy" in history.history and len(history.history["val_accuracy"]) > 0:
    val_acc = history.history["val_accuracy"][-1] * 100
    print(f"\nوردیی تاقیکردنەوە (Validation Accuracy): {val_acc:.2f}%")

# پاشەکەوتکردنی مۆدێل و ناوی پۆلەکان
model.save("leaf_model.keras")
with open("leaf_classes.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(class_names))

print("تەواو بوو! پۆلەکان:", class_names)