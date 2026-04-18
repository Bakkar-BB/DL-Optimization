# Deep Learning Optimization Project

## Project Structure

```
dl_optimization_project/
│
├── app.py                  # AI Vision PRO — Tkinter GUI app
├── train_mnist.py          # Train & save MNIST model
├── phase1_training.py      # Phase 1 — all baseline experiments
│
├── phase2/
│   └── phase2_compression.py  # Phase 2 — pruning, quantization, distillation
│
├── models/                 # Saved .h5 model files (generated)
│   ├── mnist_model.h5
│   └── cifar10_model.h5
│
├── results/                # Graphs, CSV, best model (generated)
│   ├── exp1_optimizers.png
│   ├── exp2_lr_schedulers.png
│   ├── exp3_batch_sizes.png
│   ├── exp4_regularization.png
│   ├── summary.csv
│   └── teacher_model.keras
│
└── requirements.txt
```

## Run Order

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train MNIST model (fast, ~5 min)
python train_mnist.py

# 3. Run all Phase 1 experiments (slow, ~1–3h depending on GPU)
python phase1_training.py

# 4. Launch the app (needs both .h5 files in models/)
python app.py

# 5. Phase 2 (after Phase 1 is done)
python phase2/knowledge_distillation.py
```

## Expected Results (Phase 1)

| Experiment       | Best config          | Expected acc |
|------------------|----------------------|-------------|
| Optimizers       | AdamW                | ~82%        |
| LR Schedulers    | Cosine + warmup      | ~83%        |
| Batch Sizes      | 64–128               | ~82%        |
| Regularization   | BN + Dropout + L2    | ~83–85%     |
| Teacher model    | Best of all above    | ~85%        |
