"""
================================================
PHASE 2C — Knowledge Distillation
Student CNN custom entraîné sous supervision du teacher
T=4, alpha=0.7
================================================
Prérequis : results/teacher_model.keras existe
Lancer   : python phase2c_distillation.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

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
])

train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
    .shuffle(50000).batch(64) \
    .map(lambda x, y: (augment(x, training=True), y),
         num_parallel_calls=tf.data.AUTOTUNE) \
    .prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
    .batch(64).prefetch(tf.data.AUTOTUNE)

# ================================================
# STUDENT ARCHITECTURE
# Moitié moins de filtres que le teacher
# ================================================
def build_student(name="student"):
    model = models.Sequential(name=name)

    # Block 1 — 32 filtres (teacher: 64)
    model.add(layers.Conv2D(32, (3,3), padding="same", input_shape=(32,32,3)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(32, (3,3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(0.2))

    # Block 2 — 64 filtres (teacher: 128)
    model.add(layers.Conv2D(64, (3,3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(64, (3,3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(0.24))

    # Block 3 — 128 filtres (teacher: 256)
    model.add(layers.Conv2D(128, (3,3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(0.28))

    # Head — Dense(128) (teacher: Dense(256))
    model.add(layers.Flatten())
    model.add(layers.Dense(128))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(10))  # logits — pas de softmax ici

    return model


# ================================================
# DISTILLATION MODEL
# ================================================
class DistillationModel(tf.keras.Model):
    def __init__(self, teacher, student, temperature=4.0, alpha=0.7):
        super().__init__()
        self.teacher     = teacher
        self.student     = student
        self.temperature = temperature
        self.alpha       = alpha

    def compile(self, optimizer, student_loss_fn, distillation_loss_fn):
        super().compile(optimizer=optimizer)
        self.student_loss_fn      = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn

    @staticmethod
    def _accuracy(y_true, logits):
        pred_classes = tf.argmax(logits, axis=1)
        true_classes = tf.cast(tf.squeeze(y_true), tf.int64)
        return tf.reduce_mean(
            tf.cast(tf.equal(pred_classes, true_classes), tf.float32))

    def train_step(self, data):
        x, y = data
        teacher_preds = self.teacher(x, training=False)
        with tf.GradientTape() as tape:
            student_preds = self.student(x, training=True)
            student_loss = self.student_loss_fn(y, student_preds)
            distill_loss = self.distillation_loss_fn(
                tf.nn.softmax(teacher_preds / self.temperature, axis=1),
                tf.nn.softmax(student_preds / self.temperature, axis=1)
            ) * (self.temperature ** 2)
            total_loss = ((1 - self.alpha) * student_loss
                          + self.alpha * distill_loss)
        gradients = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(
            zip(gradients, self.student.trainable_variables))
        return {
            "loss":              total_loss,
            "student_loss":      student_loss,
            "distillation_loss": distill_loss,
            "accuracy":          self._accuracy(y, student_preds),
        }

    def test_step(self, data):
        x, y = data
        student_preds = self.student(x, training=False)
        return {"accuracy": self._accuracy(y, student_preds)}


# ================================================
# LOAD TEACHER
# ================================================
print("Chargement du teacher model...")
teacher = tf.keras.models.load_model(f"{RESULTS_DIR}/teacher_model.keras")
_, teacher_acc = teacher.evaluate(test_ds, verbose=0)
teacher_size   = os.path.getsize(f"{RESULTS_DIR}/teacher_model.keras") / 1e6
teacher_params = teacher.count_params()
print(f"Teacher → acc: {teacher_acc*100:.2f}% | "
      f"params: {teacher_params:,} | taille: {teacher_size:.1f} MB")


# ================================================
# STUDENT SANS DISTILLATION (référence)
# ================================================
print(f"\n{'='*45}")
print("Student sans distillation (référence)")
print(f"{'='*45}")

student_base = build_student(name="student_base")
# Ajouter softmax pour entraînement classique
student_base_full = tf.keras.Sequential(
    student_base.layers + [layers.Activation("softmax")],
    name="student_base_full"
)
student_base_full.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
history_base = student_base_full.fit(
    train_ds, epochs=20, validation_data=test_ds,
    callbacks=[tf.keras.callbacks.EarlyStopping(
        patience=5, restore_best_weights=True)],
    verbose=1
)
student_base_full.save(f"{RESULTS_DIR}/student_no_distil.keras")
_, base_acc  = student_base_full.evaluate(test_ds, verbose=0)
base_size    = os.path.getsize(f"{RESULTS_DIR}/student_no_distil.keras") / 1e6
base_params  = student_base_full.count_params()
print(f"\nStudent (sans distil.) → acc: {base_acc*100:.2f}% | "
      f"params: {base_params:,} | taille: {base_size:.1f} MB")


# ================================================
# STUDENT AVEC DISTILLATION
# ================================================
print(f"\n{'='*45}")
print("Student avec distillation (T=4, α=0.7)")
print(f"{'='*45}")

student_distil = build_student(name="student_distil")

distil_model = DistillationModel(
    teacher=teacher,
    student=student_distil,
    temperature=4.0,
    alpha=0.7
)
distil_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    student_loss_fn=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True),
    distillation_loss_fn=tf.keras.losses.KLDivergence(),
)
history_distil = distil_model.fit(
    train_ds, epochs=20, validation_data=test_ds,
    callbacks=[tf.keras.callbacks.EarlyStopping(
        patience=5, restore_best_weights=True)],
    verbose=1
)

student_distil.save(f"{RESULTS_DIR}/student_distilled.keras")
distil_size   = os.path.getsize(f"{RESULTS_DIR}/student_distilled.keras") / 1e6
distil_params = student_distil.count_params()

# Évaluation du student distillé seul (avec softmax)
student_eval = tf.keras.Sequential(
    list(student_distil.layers) + [layers.Activation("softmax")],
    name="student_eval"
)
student_eval.compile(
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
_, distil_acc = student_eval.evaluate(test_ds, verbose=0)

print(f"\nStudent (avec distil.) → acc: {distil_acc*100:.2f}% | "
      f"params: {distil_params:,} | taille: {distil_size:.1f} MB")


# ================================================
# GRAPHIQUES
# ================================================

# Comparaison teacher / student base / student distillé
labels = ["Teacher", "Student\n(sans distil.)", "Student\n(avec distil.)"]
accs   = [teacher_acc, base_acc, distil_acc]
sizes  = [teacher_size, base_size, distil_size]
colors = ["steelblue", "coral", "seagreen"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(labels, [a*100 for a in accs], color=colors)
axes[0].set_title("Précision test (%)")
axes[0].set_ylim(70, 95)
for i, v in enumerate(accs):
    axes[0].text(i, v*100 + 0.2, f"{v*100:.1f}%",
                 ha="center", fontsize=10)

axes[1].bar(labels, sizes, color=colors)
axes[1].set_title("Taille du modèle (MB)")
for i, v in enumerate(sizes):
    axes[1].text(i, v + 0.1, f"{v:.1f} MB", ha="center", fontsize=10)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/distillation_results.png", dpi=150)
plt.close()

# Courbes d'entraînement du student distillé
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(history_distil.history["accuracy"],     label="Train")
axes[0].plot(history_distil.history["val_accuracy"], label="Validation")
axes[0].set_title("Précision — Student distillé")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Précision")
axes[0].legend()

axes[1].plot(history_distil.history["loss"],
             label="Perte totale")
axes[1].plot(history_distil.history["student_loss"],
             label="Perte hard labels")
axes[1].plot(history_distil.history["distillation_loss"],
             label="Perte distillation")
axes[1].set_title("Pertes — Student distillé")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/distillation_curves.png", dpi=150)
plt.close()

# ================================================
# RÉSUMÉ FINAL
# ================================================
print(f"\n{'='*65}")
print(f"{'Modèle':<30} {'Précision':>10} {'Taille':>8} {'Params':>12}")
print(f"{'='*65}")
print(f"{'Teacher':<30} {teacher_acc*100:>9.2f}% "
      f"{teacher_size:>7.1f}  {teacher_params:>12,}")
print(f"{'Student (sans distillation)':<30} {base_acc*100:>9.2f}% "
      f"{base_size:>7.1f}  {base_params:>12,}")
print(f"{'Student (avec distillation)':<30} {distil_acc*100:>9.2f}% "
      f"{distil_size:>7.1f}  {distil_params:>12,}")
gain = distil_acc - base_acc
print(f"\n→ Gain distillation : +{gain*100:.2f} points de précision")
print(f"→ Réduction taille  : {teacher_size/distil_size:.1f}× plus léger que le teacher")
print(f"\n✅ Distillation terminée — résultats dans {RESULTS_DIR}/")
print(f"✅ Graphiques → distillation_results.png / distillation_curves.png")