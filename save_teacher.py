"""
Script standalone — sauvegarde du teacher model
Lancer depuis le dossier projet :
    python save_teacher.py
"""

import os
import time
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

EPOCHS      = 20
BASE_BATCH  = 64
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ================================================
# DATA
# ================================================
print("Chargement CIFAR-10...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomZoom(0.1),
])

train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
    .shuffle(50000).batch(BASE_BATCH) \
    .map(lambda x, y: (augment(x, training=True), y),
         num_parallel_calls=tf.data.AUTOTUNE) \
    .prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
    .batch(BASE_BATCH).prefetch(tf.data.AUTOTUNE)

# ================================================
# MODEL
# ================================================
def build_teacher():
    reg = regularizers.l2(1e-4)
    model = models.Sequential(name="teacher_model")

    # Block 1
    model.add(layers.Conv2D(64, (3,3), padding="same",
                            kernel_regularizer=reg, input_shape=(32,32,3)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(64, (3,3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(0.2))

    # Block 2
    model.add(layers.Conv2D(128, (3,3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(128, (3,3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(0.24))

    # Block 3
    model.add(layers.Conv2D(256, (3,3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(0.28))

    # Head
    model.add(layers.Flatten())
    model.add(layers.Dense(256, kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(10, activation="softmax"))

    return model

# ================================================
# TRAIN
# ================================================
steps_per_epoch = 50000 // BASE_BATCH
total_steps     = EPOCHS * steps_per_epoch

lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=1e-3,
    decay_steps=total_steps,
    warmup_steps=steps_per_epoch * 2,
    warmup_target=1e-3,
)

model = build_teacher()
model.summary()

print(f"\nNombre de paramètres : {model.count_params():,}")

model.compile(
    optimizer=tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule, weight_decay=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nEntraînement du teacher model...")
t0 = time.time()
model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            f"{RESULTS_DIR}/teacher_model.keras",
            save_best_only=True,
            monitor="val_accuracy",
            verbose=1),
    ]
)
elapsed = time.time() - t0

# ================================================
# EVALUATION & SAVE
# ================================================
_, acc = model.evaluate(test_ds, verbose=0)
model.save("models/cifar10_model.h5")
model.save(f"{RESULTS_DIR}/teacher_model.keras")

size_keras = os.path.getsize(f"{RESULTS_DIR}/teacher_model.keras") / 1e6
size_h5    = os.path.getsize("models/cifar10_model.h5") / 1e6

print(f"""
✅ Teacher model sauvegardé !
   Précision test      : {acc*100:.2f}%
   Paramètres          : {model.count_params():,}
   Taille .keras       : {size_keras:.1f} MB
   Taille .h5          : {size_h5:.1f} MB
   Temps entraînement  : {elapsed/60:.1f} min
""")