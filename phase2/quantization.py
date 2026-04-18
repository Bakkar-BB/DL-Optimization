"""
================================================
PHASE 2B — Quantization (TFLite PTQ)
FP32 → FP16 → INT8 via TFLite Post-Training Quantization
================================================
Prérequis : results/teacher_model.keras existe
Lancer   : python phase2b_quantization.py
"""

import os
import time
import numpy as np
import tensorflow as tf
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

# ================================================
# LOAD TEACHER
# ================================================
print("Chargement du teacher model...")
teacher   = tf.keras.models.load_model(f"{RESULTS_DIR}/teacher_model.keras")
base_size = os.path.getsize(f"{RESULTS_DIR}/teacher_model.keras") / 1e6

# ================================================
# UTILS
# ================================================
def evaluate_tflite(interpreter, x_test, y_test, n_samples=2000):
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    correct = 0
    for i in range(n_samples):
        img = x_test[i:i+1].astype(input_details[0]["dtype"])
        interpreter.set_tensor(input_details[0]["index"], img)
        interpreter.invoke()
        pred = interpreter.get_tensor(output_details[0]["index"])
        if np.argmax(pred) == y_test[i][0]:
            correct += 1
    return correct / n_samples

def measure_inference_time(interpreter, x_sample, n=200):
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    img = x_sample[:1].astype(input_details[0]["dtype"])
    # Warmup
    for _ in range(10):
        interpreter.set_tensor(input_details[0]["index"], img)
        interpreter.invoke()
    t0 = time.time()
    for _ in range(n):
        interpreter.set_tensor(input_details[0]["index"], img)
        interpreter.invoke()
    return (time.time() - t0) / n * 1000  # ms

def representative_dataset():
    for i in range(200):
        yield [x_train[i:i+1]]

# ================================================
# QUANTIZATION SCHEMES
# ================================================
schemes = {
    "FP32 (baseline)": "fp32",
    "FP16":            "fp16",
    "INT8 (PTQ)":      "int8",
}

results = []

for name, scheme in schemes.items():
    print(f"\n{'='*45}")
    print(f"Quantification : {name}")
    print(f"{'='*45}")

    converter = tf.lite.TFLiteConverter.from_keras_model(teacher)

    if scheme == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    elif scheme == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type  = tf.float32
        converter.inference_output_type = tf.float32

    tflite_model = converter.convert()

    # Sauvegarde
    safe_name   = name.replace(" ", "_").replace("(", "").replace(")", "")
    tflite_path = f"{RESULTS_DIR}/model_{safe_name}.tflite"
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    size = os.path.getsize(tflite_path) / 1e6

    # Évaluation
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    acc        = evaluate_tflite(interpreter, x_test, y_test)
    infer_time = measure_inference_time(interpreter, x_test)

    print(f"Précision test    : {acc*100:.2f}%")
    print(f"Taille modèle     : {size:.1f} MB")
    print(f"Temps d'inférence : {infer_time:.2f} ms/image")

    results.append((name, acc, size, infer_time))

# ================================================
# GRAPHIQUES
# ================================================
names  = [r[0] for r in results]
accs   = [r[1] * 100 for r in results]
sizes  = [r[2] for r in results]
times  = [r[3] for r in results]
colors = ["steelblue", "coral", "seagreen"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].bar(names, accs, color=colors)
axes[0].set_title("Précision test (%)")
axes[0].set_ylim(75, 95)
for i, v in enumerate(accs):
    axes[0].text(i, v + 0.1, f"{v:.1f}%", ha="center", fontsize=9)

axes[1].bar(names, sizes, color=colors)
axes[1].set_title("Taille du modèle (MB)")
for i, v in enumerate(sizes):
    axes[1].text(i, v + 0.1, f"{v:.1f}", ha="center", fontsize=9)

axes[2].bar(names, times, color=colors)
axes[2].set_title("Temps d'inférence (ms/image)")
for i, v in enumerate(times):
    axes[2].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/quantization_results.png", dpi=150)
plt.close()

# ================================================
# RÉSUMÉ
# ================================================
print(f"\n{'='*60}")
print(f"{'Config':<20} {'Précision':>10} {'Taille (MB)':>12} {'ms/img':>8}")
print(f"{'='*60}")
for name, acc, size, t in results:
    print(f"{name:<20} {acc*100:>9.2f}% {size:>11.1f} {t:>7.2f}")
print(f"\n✅ Quantization terminée — résultats dans {RESULTS_DIR}/")
print(f"✅ Graphique            → {RESULTS_DIR}/quantization_results.png")