"""
================================================
PHASE 1 — Deep Learning Optimization Project
CIFAR-10 Baseline Training & Comparison
================================================
Experiments:
  1. Optimizer comparison   (Adam, SGD+momentum, RMSprop, AdamW)
  2. LR Scheduler comparison (Cosine, Step, Exponential, Constant)
  3. Batch size comparison   (32, 64, 128, 256)
  4. Regularization study    (None, Dropout, BatchNorm, L2, Full)
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# ================================================
# CONFIG
# ================================================
EPOCHS       = 20
BASE_BATCH   = 64
RESULTS_DIR  = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ================================================
# DATA
# ================================================
def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    # Data augmentation (applied only on training)
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom(0.1),
    ])

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
        .shuffle(50000) \
        .batch(BASE_BATCH) \
        .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE) \
        .prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
        .batch(BASE_BATCH) \
        .prefetch(tf.data.AUTOTUNE)

    return (x_train, y_train), (x_test, y_test), train_ds, test_ds


# ================================================
# MODEL — Strong VGG-style baseline
# ================================================
def build_model(
    dropout_rate=0.4,
    use_batchnorm=True,
    l2_lambda=0.0,
    name="baseline"
):
    reg = regularizers.l2(l2_lambda) if l2_lambda > 0 else None

    model = models.Sequential(name=name)

    # Block 1
    model.add(layers.Conv2D(64, (3,3), padding="same", kernel_regularizer=reg,
                            input_shape=(32,32,3)))
    if use_batchnorm: model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(64, (3,3), padding="same", kernel_regularizer=reg))
    if use_batchnorm: model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(dropout_rate * 0.5))

    # Block 2
    model.add(layers.Conv2D(128, (3,3), padding="same", kernel_regularizer=reg))
    if use_batchnorm: model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(128, (3,3), padding="same", kernel_regularizer=reg))
    if use_batchnorm: model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(dropout_rate * 0.6))

    # Block 3
    model.add(layers.Conv2D(256, (3,3), padding="same", kernel_regularizer=reg))
    if use_batchnorm: model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Dropout(dropout_rate * 0.7))

    # Head
    model.add(layers.Flatten())
    model.add(layers.Dense(256, kernel_regularizer=reg))
    if use_batchnorm: model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(10, activation="softmax"))

    return model


# ================================================
# TRAINING HELPER
# ================================================
def train_model(model, optimizer, train_ds, test_ds,
                epochs=EPOCHS, lr_schedule=None, label=""):
    if lr_schedule is not None:
        optimizer = optimizer.__class__(learning_rate=lr_schedule,
                                        **{k: v for k, v in optimizer.get_config().items()
                                           if k != "learning_rate"})

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    ]

    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    elapsed = time.time() - t0

    _, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"  [{label}] Test acc: {test_acc:.4f} | Time: {elapsed:.1f}s")
    return history, test_acc, elapsed


# ================================================
# EXPERIMENT 1 — Optimizers
# ================================================
def experiment_optimizers(train_ds, test_ds):
    print("\n" + "="*50)
    print("EXP 1: Optimizer Comparison")
    print("="*50)

    configs = {
        "Adam":         tf.keras.optimizers.Adam(learning_rate=1e-3),
        "SGD+momentum": tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
        "RMSprop":      tf.keras.optimizers.RMSprop(learning_rate=1e-3),
        "AdamW":        tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
    }

    results = {}
    for name, opt in configs.items():
        model = build_model(name=f"opt_{name.lower().replace('+','_')}")
        history, acc, t = train_model(model, opt, train_ds, test_ds, label=name)
        results[name] = {"history": history, "acc": acc, "time": t}

    # Save best (Adam)
    build_model(name="adam_final").compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, r in results.items():
        axes[0].plot(r["history"].history["val_accuracy"], label=name)
        axes[1].plot(r["history"].history["val_loss"], label=name)
    axes[0].set_title("Val Accuracy — Optimizers"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].set_title("Val Loss — Optimizers");     axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/exp1_optimizers.png", dpi=150)
    plt.close()

    return results


# ================================================
# EXPERIMENT 2 — LR Schedulers
# ================================================
def experiment_lr_schedulers(train_ds, test_ds):
    print("\n" + "="*50)
    print("EXP 2: LR Scheduler Comparison")
    print("="*50)

    steps_per_epoch = 50000 // BASE_BATCH
    total_steps = EPOCHS * steps_per_epoch

    schedules = {
        "Constant":    1e-3,
        "CosineDecay": tf.keras.optimizers.schedules.CosineDecay(
                            initial_learning_rate=1e-3, decay_steps=total_steps),
        "StepDecay":   tf.keras.optimizers.schedules.ExponentialDecay(
                            initial_learning_rate=1e-2, decay_steps=steps_per_epoch*5, decay_rate=0.5),
        "WarmupCosine":tf.keras.optimizers.schedules.CosineDecay(
                            initial_learning_rate=1e-3, decay_steps=total_steps,
                            warmup_steps=steps_per_epoch*2, warmup_target=1e-3),
    }

    results = {}
    for name, sched in schedules.items():
        model = build_model(name=f"lr_{name.lower()}")
        opt = tf.keras.optimizers.Adam(learning_rate=sched)
        model.compile(optimizer=opt,
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        t0 = time.time()
        history = model.fit(train_ds, validation_data=test_ds, epochs=EPOCHS,
                            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,
                                       restore_best_weights=True)], verbose=1)
        elapsed = time.time() - t0
        _, acc = model.evaluate(test_ds, verbose=0)
        results[name] = {"history": history, "acc": acc, "time": elapsed}
        print(f"  [{name}] Test acc: {acc:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, r in results.items():
        axes[0].plot(r["history"].history["val_accuracy"], label=name)
        axes[1].plot(r["history"].history["val_loss"], label=name)
    axes[0].set_title("Val Accuracy — LR Schedulers"); axes[0].legend()
    axes[1].set_title("Val Loss — LR Schedulers");     axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/exp2_lr_schedulers.png", dpi=150)
    plt.close()

    return results


# ================================================
# EXPERIMENT 3 — Batch Size
# ================================================
def experiment_batch_sizes(x_train, y_train, x_test, y_test):
    print("\n" + "="*50)
    print("EXP 3: Batch Size Comparison")
    print("="*50)

    batch_sizes = [32, 64, 128, 256]
    results = {}

    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
    ])

    for bs in batch_sizes:
        # Scale LR linearly with batch size (linear scaling rule)
        lr = 1e-3 * (bs / 64)

        train_ds_b = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
            .shuffle(50000).batch(bs) \
            .map(lambda x, y: (augment(x, training=True), y),
                 num_parallel_calls=tf.data.AUTOTUNE) \
            .prefetch(tf.data.AUTOTUNE)

        test_ds_b = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
            .batch(bs).prefetch(tf.data.AUTOTUNE)

        model = build_model(name=f"bs_{bs}")
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
        model.compile(optimizer=opt,
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])

        t0 = time.time()
        history = model.fit(train_ds_b, validation_data=test_ds_b, epochs=EPOCHS,
                            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,
                                       restore_best_weights=True)], verbose=1)
        elapsed = time.time() - t0
        _, acc = model.evaluate(test_ds_b, verbose=0)
        results[bs] = {"history": history, "acc": acc, "time": elapsed, "lr": lr}
        print(f"  [BS={bs}] Test acc: {acc:.4f} | LR={lr:.5f} | Time: {elapsed:.1f}s")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for bs, r in results.items():
        axes[0].plot(r["history"].history["val_accuracy"], label=f"bs={bs}")
        axes[1].plot(r["history"].history["val_loss"], label=f"bs={bs}")
    axes[0].set_title("Val Accuracy — Batch Size"); axes[0].legend()
    axes[1].set_title("Val Loss — Batch Size");     axes[1].legend()

    # Accuracy vs Training time
    bs_list  = list(results.keys())
    acc_list = [results[bs]["acc"] for bs in bs_list]
    t_list   = [results[bs]["time"] for bs in bs_list]
    axes[2].scatter(t_list, acc_list, s=100, color="steelblue")
    for bs, t, a in zip(bs_list, t_list, acc_list):
        axes[2].annotate(f"bs={bs}", (t, a), textcoords="offset points", xytext=(5, 5))
    axes[2].set_xlabel("Training Time (s)"); axes[2].set_ylabel("Test Accuracy")
    axes[2].set_title("Accuracy vs. Compute Cost")

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/exp3_batch_sizes.png", dpi=150)
    plt.close()

    return results


# ================================================
# EXPERIMENT 4 — Regularization
# ================================================
def experiment_regularization(train_ds, test_ds):
    print("\n" + "="*50)
    print("EXP 4: Regularization Comparison")
    print("="*50)

    configs = {
        "No regularization": dict(dropout_rate=0.0, use_batchnorm=False, l2_lambda=0.0),
        "Dropout only":      dict(dropout_rate=0.4, use_batchnorm=False, l2_lambda=0.0),
        "BatchNorm only":    dict(dropout_rate=0.0, use_batchnorm=True,  l2_lambda=0.0),
        "L2 only":           dict(dropout_rate=0.0, use_batchnorm=False, l2_lambda=1e-4),
        "Full (BN+Drop+L2)": dict(dropout_rate=0.4, use_batchnorm=True,  l2_lambda=1e-4),
    }

    results = {}
    for name, cfg in configs.items():
        safe_name = ''.join(c if c.isalnum() or c in '_-' else '_' for c in name.lower().replace(' ', '_'))[:20]
        model = build_model(**cfg, name=f"reg_{safe_name}")
        opt = tf.keras.optimizers.Adam(1e-3)
        model.compile(optimizer=opt,
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        t0 = time.time()
        history = model.fit(train_ds, validation_data=test_ds, epochs=EPOCHS,
                            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,
                                       restore_best_weights=True)], verbose=1)
        elapsed = time.time() - t0
        _, acc = model.evaluate(test_ds, verbose=0)
        results[name] = {"history": history, "acc": acc, "time": elapsed}
        print(f"  [{name}] Test acc: {acc:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, r in results.items():
        train_acc = r["history"].history["accuracy"]
        val_acc   = r["history"].history["val_accuracy"]
        gap = [tr - vl for tr, vl in zip(train_acc, val_acc)]
        axes[0].plot(val_acc, label=name)
        axes[1].plot(gap, label=name)
    axes[0].set_title("Val Accuracy — Regularization"); axes[0].legend(fontsize=8)
    axes[1].set_title("Overfitting Gap (train - val acc)"); axes[1].legend(fontsize=8)
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/exp4_regularization.png", dpi=150)
    plt.close()

    return results


# ================================================
# SUMMARY TABLE
# ================================================
def save_summary(exp1, exp2, exp3, exp4):
    import csv
    rows = []

    for name, r in exp1.items():
        rows.append(["Optimizer", name, f"{r['acc']:.4f}", f"{r['time']:.1f}"])
    for name, r in exp2.items():
        rows.append(["LR Scheduler", name, f"{r['acc']:.4f}", f"{r['time']:.1f}"])
    for bs, r in exp3.items():
        rows.append(["Batch Size", str(bs), f"{r['acc']:.4f}", f"{r['time']:.1f}"])
    for name, r in exp4.items():
        rows.append(["Regularization", name, f"{r['acc']:.4f}", f"{r['time']:.1f}"])

    path = f"{RESULTS_DIR}/summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Experiment", "Config", "Test Accuracy", "Training Time (s)"])
        writer.writerows(rows)

    print(f"\n✅ Summary saved to {path}")
    print(f"\n{'Experiment':<18} {'Config':<25} {'Acc':>8} {'Time(s)':>10}")
    print("-" * 65)
    for row in rows:
        print(f"{row[0]:<18} {row[1]:<25} {row[2]:>8} {row[3]:>10}")


# ================================================
# SAVE BEST MODEL (for Phase 2)
# ================================================
def save_best_model(x_train, y_train, test_ds):
    print("\n" + "="*50)
    print("Saving best model for Phase 2 (teacher model)")
    print("="*50)

    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom(0.1),
    ])

    steps_per_epoch = 50000 // BASE_BATCH
    total_steps = EPOCHS * steps_per_epoch

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
        .shuffle(50000).batch(BASE_BATCH) \
        .map(lambda x, y: (augment(x, training=True), y),
             num_parallel_calls=tf.data.AUTOTUNE) \
        .prefetch(tf.data.AUTOTUNE)

    model = build_model(dropout_rate=0.4, use_batchnorm=True, l2_lambda=1e-4,
                        name="teacher_model")

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-3,
        decay_steps=total_steps,
        warmup_steps=steps_per_epoch * 2,
        warmup_target=1e-3,
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(train_ds, validation_data=test_ds, epochs=EPOCHS,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,
                         restore_best_weights=True),
                         tf.keras.callbacks.ModelCheckpoint(
                             f"{RESULTS_DIR}/teacher_model.keras",
                             save_best_only=True, monitor="val_accuracy")
                         ])

    _, acc = model.evaluate(test_ds, verbose=0)
    print(f"\n✅ Teacher model saved | Final test acc: {acc:.4f}")
    model.save("cifar10_model.h5")
    print("✅ cifar10_model.h5 saved (for AI Vision PRO app)")


# ================================================
# MAIN
# ================================================
if __name__ == "__main__":
    print("Loading CIFAR-10...")
    (x_train, y_train), (x_test, y_test), train_ds, test_ds = load_data()

    # Comment out experiments that already finished ✅
    # exp1 = experiment_optimizers(train_ds, test_ds)      # ✅ done
    # exp2 = experiment_lr_schedulers(train_ds, test_ds)   # ✅ done
    # exp3 = experiment_batch_sizes(x_train, y_train, x_test, y_test)  # ✅ done
    exp4 = experiment_regularization(train_ds, test_ds)    # ← only this runs

    # Load previous results from saved graphs (just for summary)
    # Since we can't reload histories, pass empty dicts for done experiments
    save_summary({}, {}, {}, exp4)
    save_best_model(x_train, y_train, test_ds)

    print("\n✅ Phase 1 complete!")