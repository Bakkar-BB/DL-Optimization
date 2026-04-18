import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk, ImageOps
import numpy as np
import tensorflow as tf

model_mnist = tf.keras.models.load_model("models/mnist_model.h5")
model_cifar = tf.keras.models.load_model("models/cifar10_model.h5")

classes = ["airplane","automobile","bird","cat","deer",
           "dog","frog","horse","ship","truck"]

MNIST_THRESHOLD = 0.85
GAP_THRESHOLD   = 0.20

def process(path):
    img = Image.open(path).convert("RGB")

    img_display = img.resize((250,250))
    img_tk = ImageTk.PhotoImage(img_display)
    panel.config(image=img_tk)
    panel.image = img_tk

    # CIFAR inference
    img_cifar = img.resize((32,32))
    arr_cifar = np.expand_dims(np.array(img_cifar) / 255.0, axis=0)
    pred_cifar = model_cifar.predict(arr_cifar, verbose=0)[0]
    prob_cifar = np.max(pred_cifar)

    # MNIST inference
    img_mnist = ImageOps.fit(img.convert("L"), (28,28))
    arr_mnist = np.array(img_mnist)
    arr_mnist = 255 - arr_mnist
    arr_mnist = (arr_mnist / 255.0 > 0.5).astype(float)
    arr_mnist = np.expand_dims(np.expand_dims(arr_mnist, 0), -1)
    pred_mnist   = model_mnist.predict(arr_mnist, verbose=0)[0]
    prob_mnist   = np.max(pred_mnist)
    classe_mnist = np.argmax(pred_mnist)

    # Decision: confidence gap
    if prob_mnist > MNIST_THRESHOLD and (prob_mnist - prob_cifar) > GAP_THRESHOLD:
        text = f"🔢 Chiffre : {classe_mnist}\nProbabilité : {prob_mnist:.2f}"
    else:
        top3 = np.argsort(pred_cifar)[-3:][::-1]
        text = "📊 Objet (Top 3):\n\n"
        for i in top3:
            text += f"{classes[i]} : {pred_cifar[i]:.2f}\n"

    result_label.config(text=text)

def upload_image():
    path = filedialog.askopenfilename()
    if path:
        process(path)

root = tk.Tk()
root.title("AI Vision PRO")
root.geometry("400x500")
root.configure(bg="#1e1e2f")

tk.Label(root, text="🤖 AI Vision PRO", font=("Arial",18,"bold"),
         fg="#00ffcc", bg="#1e1e2f").pack(pady=10)

tk.Button(root, text="Choisir image", command=upload_image,
          bg="#4CAF50", fg="white", font=("Arial",12)).pack(pady=10)

panel = tk.Label(root, bg="#1e1e2f")
panel.pack()

result_label = tk.Label(root, text="Résultat ici", font=("Arial",12),
                        fg="white", bg="#1e1e2f")
result_label.pack(pady=20)

root.mainloop()
