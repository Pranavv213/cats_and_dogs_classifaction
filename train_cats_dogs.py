import os
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models

# ==================================================
# CONFIG
# ==================================================

DATASET_PATH = "catsanddogs"

TRAIN_DIR = os.path.join(DATASET_PATH, "train")
TEST_DIR = os.path.join(DATASET_PATH, "test")

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 10

# ==================================================
# REMOVE INVALID IMAGES
# ==================================================

def remove_invalid_images(folder):
    print(f"\nChecking images inside: {folder}")

    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif")

    total = 0
    removed = 0

    for root, _, files in os.walk(folder):
        for file in files:

            total += 1
            path = os.path.join(root, file)

            if not file.lower().endswith(valid_extensions):
                print(f"Removed invalid extension: {path}")
                os.remove(path)
                removed += 1
                continue

            try:
                img = Image.open(path)
                img.verify()
            except Exception:
                print(f"Removed corrupted image: {path}")
                os.remove(path)
                removed += 1

    print(f"Total checked: {total}")
    print(f"Removed: {removed}")
    print(f"Valid images: {total - removed}")


print("=" * 60)
print("STEP 1 : VERIFYING DATASET")
print("=" * 60)

remove_invalid_images(TRAIN_DIR)
remove_invalid_images(TEST_DIR)

# ==================================================
# LOAD DATASET
# ==================================================

print("\n" + "=" * 60)
print("STEP 2 : LOADING TRAIN DATASET")
print("=" * 60)

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("\n" + "=" * 60)
print("STEP 3 : LOADING TEST DATASET")
print("=" * 60)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names

print("\nClasses Found:")
print(class_names)

# ==================================================
# PERFORMANCE OPTIMIZATION
# ==================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# ==================================================
# CNN MODEL
# ==================================================

print("\n" + "=" * 60)
print("STEP 4 : BUILDING CNN")
print("=" * 60)

model = models.Sequential([

    layers.Rescaling(1./255,
                     input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),

    layers.Conv2D(32, (3,3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3,3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])

model.summary()

# ==================================================
# COMPILE
# ==================================================

print("\n" + "=" * 60)
print("STEP 5 : COMPILING MODEL")
print("=" * 60)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ==================================================
# TRAINING
# ==================================================

print("\n" + "=" * 60)
print("STEP 6 : TRAINING STARTED")
print("=" * 60)

history = model.fit(
    train_ds,
    epochs=EPOCHS,
    verbose=1
)

# ==================================================
# EVALUATION
# ==================================================

print("\n" + "=" * 60)
print("STEP 7 : EVALUATING MODEL")
print("=" * 60)

loss, accuracy = model.evaluate(test_ds)

print("\nFINAL TEST ACCURACY:")
print(f"{accuracy * 100:.2f}%")

# ==================================================
# SAVE MODEL
# ==================================================

print("\n" + "=" * 60)
print("STEP 8 : SAVING MODEL")
print("=" * 60)

model.save("cats_vs_dogs_cnn.keras")

print("Model saved as:")
print("cats_vs_dogs_cnn.keras")

print("\nTRAINING COMPLETED SUCCESSFULLY")