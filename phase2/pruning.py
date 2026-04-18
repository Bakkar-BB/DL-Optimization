"""
================================================
PHASE 2A — Pruning
Magnitude pruning progressif sur le teacher model
================================================
Prérequis : results/teacher_model.keras existe
Lancer   : python phase2a_pruning.py
"""

import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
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
# LOAD TEACHER
# ================================================
print("Chargement du teacher model...")
teacher = tf.keras.models.load_model(f"{RESULTS_DIR}/teacher_model.keras")
_, base_acc = teacher.evaluate(test_ds, verbose=0)
base_size   = os.path.getsize(f"{RESULTS_DIR}/teacher_model.keras") / 1e6
print(f"Teacher baseline → acc: {base_acc:.4f} | taille: {base_size:.1f} MB")

# ================================================
# PRUNING LOOP
# ================================================
sparsity_targets = [0.50, 0.75, 0.90]
results = [("Baseline (0%)", base_acc, base_size)]

for sparsity in sparsity_targets:
    print(f"\n{'='*45}")
    print(f"Pruning — sparsité cible : {int(sparsity*100)}%")
    print(f"{'='*45}")

    model = tf.keras.models.load_model(f"{RESULTS_DIR}/teacher_model.keras")

    # Magnitude pruning — mise à zéro des poids les plus faibles
    for layer in model.layers:
        weights = layer.get_weights()
        new_weights = []
        for w in weights:
            if len(w.shape) >= 2:
                threshold = np.percentile(np.abs(w), sparsity * 100)
                mask = (np.abs(w) >= threshold).astype(w.dtype)
                new_weights.append(w * mask)
            else:
                new_weights.append(w)
        if new_weights:
            layer.set_weights(new_weights)

    # Fine-tuning 3 époques pour récupérer la précision
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.fit(train_ds, epochs=3, validation_data=test_ds, verbose=1)

    # Évaluation
    _, acc = model.evaluate(test_ds, verbose=0)

    # Sparsité réelle
    total_w, zero_w = 0, 0
    for layer in model.layers:
        for w in layer.get_weights():
            if len(w.shape) >= 2:
                total_w += w.size
                zero_w  += np.sum(w == 0)
    real_sparsity = zero_w / total_w if total_w > 0 else 0

    # Sauvegarde
    save_path = f"{RESULTS_DIR}/pruned_{int(sparsity*100)}.keras"
    model.save(save_path)
    size = os.path.getsize(save_path) / 1e6

    print(f"Sparsité réelle : {real_sparsity*100:.1f}%")
    print(f"Précision test  : {acc*100:.2f}%")
    print(f"Taille modèle   : {size:.1f} MB")
    results.append((f"Sparsité {int(sparsity*100)}%", acc, size))

# ================================================
# GRAPHIQUE
# ================================================
labels = [r[0] for r in results]
accs   = [r[1] * 100 for r in results]
sizes  = [r[2] for r in results]
colors = ["steelblue"] + ["coral"] * len(sparsity_targets)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(labels, accs, color=colors)
axes[0].axhline(base_acc*100, color="steelblue",
                linestyle="--", linewidth=1,
                label=f"Baseline {base_acc*100:.1f}%")
axes[0].set_title("Précision test selon le taux d'élagage")
axes[0].set_ylabel("Précision (%)")
axes[0].set_ylim(70, 95)
axes[0].legend()
for i, v in enumerate(accs):
    axes[0].text(i, v + 0.2, f"{v:.1f}%", ha="center", fontsize=9)

axes[1].bar(labels, sizes, color=colors)
axes[1].set_title("Taille du modèle selon le taux d'élagage")
axes[1].set_ylabel("Taille (MB)")
for i, v in enumerate(sizes):
    axes[1].text(i, v + 0.1, f"{v:.1f} MB", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/pruning_results.png", dpi=150)
plt.close()

# ================================================
# RÉSUMÉ
# ================================================
print(f"\n{'='*50}")
print(f"{'Config':<20} {'Précision':>10} {'Taille (MB)':>12}")
print(f"{'='*50}")
for label, acc, size in results:
    print(f"{label:<20} {acc*100:>9.2f}% {size:>11.1f}")
print(f"\n✅ Pruning terminé — résultats dans {RESULTS_DIR}/")
print(f"✅ Graphique       → {RESULTS_DIR}/pruning_results.png")