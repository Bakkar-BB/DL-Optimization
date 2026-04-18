import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import time
import random

RESULTS_DIR = "results"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Color palette - vibrant neon theme (using valid Tkinter colors)
COLORS = {
    'bg': 'peach puff',
    'surface': 'bisque3',
    'surface_hover': 'LightCyan3',
    'primary': 'light goldenrod',
    'primary_dark': 'seashell3',
    'secondary': 'SlateBlue2',
    'accent': 'LightBlue3',
    'accent2': 'LightBlue4',
    'text': 'lavender',
    'text_muted': 'deep sky blue',
    'success': 'gold2',
    'error': 'red4',
    'gradient_start': 'thistle4',
    'gradient_end': 'MediumPurple3',
    'text_light': 'white',
    'text_secondary': '#cccccc',
    'button_hover': 'ActiveBackground'
}

# ================================================
# Chargement des modèles
# ================================================
print("Chargement des modèles...")

keras_models = {}
tflite_models = {}

keras_models["Teacher"] = tf.keras.models.load_model(
    f"{RESULTS_DIR}/teacher_model.keras")
print("✅ Teacher chargé")

for sparsity in [50, 75, 90]:
    path = f"{RESULTS_DIR}/pruned_{sparsity}.keras"
    if os.path.exists(path):
        keras_models[f"Pruned {sparsity}%"] = tf.keras.models.load_model(path)
        print(f"✅ Pruned {sparsity}% chargé")

student_path = f"{RESULTS_DIR}/student_distilled.keras"
if os.path.exists(student_path):
    student = tf.keras.models.load_model(student_path)
    student_eval = tf.keras.Sequential(
        list(student.layers) + [tf.keras.layers.Activation("softmax")])
    keras_models["Student distillé"] = student_eval
    print("✅ Student distillé chargé")

for name, fname in [("TFLite FP16", "model_FP16.tflite"),
                    ("TFLite INT8", "model_INT8_PTQ_.tflite")]:
    path = f"{RESULTS_DIR}/{fname}"
    if os.path.exists(path):
        interp = tf.lite.Interpreter(model_path=path)
        interp.allocate_tensors()
        tflite_models[name] = interp
        print(f"✅ {name} chargé")

print("✅ Tous les modèles prêts !\n")


# ================================================
# Prédiction
# ================================================
def predict_keras(model, img):
    arr = np.array(img.resize((32, 32))) / 255.0
    arr = np.expand_dims(arr, axis=0).astype("float32")
    t0 = time.time()
    preds = model.predict(arr, verbose=0)[0]
    elapsed = (time.time() - t0) * 1000
    return CLASSES[np.argmax(preds)], np.max(preds), elapsed


def predict_tflite(interp, img):
    arr = np.array(img.resize((32, 32))) / 255.0
    arr = np.expand_dims(arr, axis=0).astype("float32")
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()
    t0 = time.time()
    interp.set_tensor(input_details[0]["index"], arr)
    interp.invoke()
    preds = interp.get_tensor(output_details[0]["index"])[0]
    elapsed = (time.time() - t0) * 1000
    return CLASSES[np.argmax(preds)], np.max(preds), elapsed


# ================================================
# Interface avec animations
# ================================================
class AnimatedButton(tk.Canvas):
    def __init__(self, parent, text, command, width=200, height=45, **kwargs):
        super().__init__(parent, width=width, height=height,
                         highlightthickness=0, bg=COLORS['bg'], **kwargs)
        self.command = command
        self.text = text
        self.width = width
        self.height = height

        # Animation variables
        self.hover_animation = None
        self.scale = 1.0

        # Create button background
        self.create_rounded_rect(2, 2, width - 2, height - 2, 15,
                                 fill=COLORS['primary'], tags="bg")
        self.create_text(width / 2, height / 2, text=text,
                         fill=COLORS['text_light'],
                         font=("Arial", 12, "bold"), tags="text")

        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)
        self.bind("<Button-1>", self.on_click)

    def create_rounded_rect(self, x1, y1, x2, y2, radius, **kwargs):
        points = [x1 + radius, y1,
                  x2 - radius, y1,
                  x2, y1,
                  x2, y1 + radius,
                  x2, y2 - radius,
                  x2, y2,
                  x2 - radius, y2,
                  x1 + radius, y2,
                  x1, y2,
                  x1, y2 - radius,
                  x1, y1 + radius,
                  x1, y1]
        return self.create_polygon(points, smooth=True, **kwargs)

    def on_enter(self, e):
        self.itemconfig("bg", fill=COLORS['primary_dark'])

    def on_leave(self, e):
        self.itemconfig("bg", fill=COLORS['primary'])

    def on_click(self, e):
        self.configure(bg=COLORS['primary_dark'])
        self.after(100, lambda: self.configure(bg=COLORS['bg']))
        self.after(50, self.command)


class GradientFrame(tk.Frame):
    def __init__(self, parent, width, height, color1, color2, **kwargs):
        super().__init__(parent, width=width, height=height, **kwargs)
        self.pack_propagate(False)
        self.color1 = color1
        self.color2 = color2
        self.create_gradient()

    def hex_to_rgb(self, color):
        """Convert named color or hex to RGB tuple"""
        if color.startswith('#'):
            r = int(color[1:3], 16)
            g = int(color[3:5], 16)
            b = int(color[5:7], 16)
            return (r, g, b)
        else:
            # For named colors, use tk.winfo_rgb as fallback
            try:
                # This is a limitation - named colors need manual conversion
                # For simplicity, we'll use a basic color map or assume hex
                return (150, 100, 150)  # Default fallback
            except:
                return (150, 100, 150)

    def create_gradient(self):
        width = self.winfo_reqwidth()
        height = self.winfo_reqheight()

        # Create a canvas for the gradient
        canvas = tk.Canvas(self, width=width, height=height,
                           highlightthickness=0, bg=COLORS['surface'])
        canvas.pack(fill="both", expand=True)

        # Get RGB values (handle both hex and named colors)
        try:
            r1, g1, b1 = self.hex_to_rgb(self.color1)
            r2, g2, b2 = self.hex_to_rgb(self.color2)
        except:
            # Fallback for named colors
            r1, g1, b1 = (180, 140, 180)
            r2, g2, b2 = (147, 112, 219)

        # Create gradient by drawing lines
        for i in range(height):
            ratio = i / height
            r = int(r1 * (1 - ratio) + r2 * ratio)
            g = int(g1 * (1 - ratio) + g2 * ratio)
            b = int(b1 * (1 - ratio) + b2 * ratio)
            color = f'#{r:02x}{g:02x}{b:02x}'
            canvas.create_line(0, i, width, i, fill=color, width=1)


class ModernTable(ttk.Treeview):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        # Configure style with COLORS dictionary
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Modern.Treeview",
                        background=COLORS['surface'],
                        foreground=COLORS['text'],
                        fieldbackground=COLORS['surface'],
                        font=("Arial", 11),
                        rowheight=40)
        style.configure("Modern.Treeview.Heading",
                        background=COLORS['primary'],
                        foreground=COLORS['text_light'],
                        font=("Arial", 11, "bold"),
                        relief="flat")
        style.map("Modern.Treeview.Heading",
                  background=[('active', COLORS['primary_dark'])])

        self.configure(style="Modern.Treeview")

        # Add hover effect
        self.bind('<Motion>', self.on_motion)
        self.current_item = None

    def on_motion(self, event):
        item = self.identify_row(event.y)
        if item != self.current_item:
            if self.current_item:
                self.set(self.current_item, background=COLORS['surface'])
            if item:
                self.set(item, background=COLORS['surface_hover'])
            self.current_item = item


# ================================================
# Interface principale
# ================================================
root = tk.Tk()
root.title("DL Model  — Comparaison")
root.geometry("1400x850")
root.configure(bg=COLORS['bg'])

# Gradient header
header = GradientFrame(root, 1400, 100, COLORS['gradient_start'], COLORS['gradient_end'])
header.pack(fill="x")

# Title with glow effect
title_frame = tk.Frame(header, bg=COLORS['gradient_start'])
title_frame.place(relx=0.5, rely=0.5, anchor="center")

title = tk.Label(title_frame,
                 text=" DL Model-Comparaison",
                 font=("Arial", 28, "bold"),
                 fg=COLORS['text_light'],
                 bg=COLORS['gradient_start'])
title.pack()

subtitle = tk.Label(title_frame,
                    text="Multi-Model Neural Network Comparison",
                    font=("Arial", 12),
                    fg=COLORS['text_secondary'],
                    bg=COLORS['gradient_start'])
subtitle.pack()

# Main content frame
main_frame = tk.Frame(root, bg=COLORS['bg'])
main_frame.pack(fill="both", expand=True, padx=30, pady=20)

# Left panel - Image section
left_panel = tk.Frame(main_frame, bg=COLORS['surface'], relief="flat", bd=0)
left_panel.pack(side="left", fill="both", expand=True, padx=(0, 15))

# Image container with border
image_container = tk.Frame(left_panel, bg=COLORS['primary'], bd=2, relief="flat")
image_container.pack(pady=20, padx=20, fill="both", expand=True)

# Create a frame for the image to handle background properly
image_bg = tk.Frame(image_container, bg=COLORS['surface'])
image_bg.pack(fill="both", expand=True, padx=5, pady=5)

panel_image = tk.Label(image_bg, bg=COLORS['surface'],
                       text="🖼️\n\nNo Image\nSelected",
                       font=("Arial", 14, "bold"),
                       fg=COLORS['text_muted'],
                       justify="center")
panel_image.pack(fill="both", expand=True)

# Upload button
upload_btn = AnimatedButton(left_panel, "📂 Choose Image", lambda: choisir_image(),
                            width=200, height=45)
upload_btn.pack(pady=15)

label_path = tk.Label(left_panel, text="No image selected",
                      fg=COLORS['text_muted'], bg=COLORS['surface'],
                      font=("Arial", 10))
label_path.pack()

# Stats panel
stats_frame = tk.Frame(left_panel, bg=COLORS['surface'])
stats_frame.pack(pady=20, padx=20, fill="x")

stats_title = tk.Label(stats_frame, text="📊 Model Statistics",
                       font=("Arial", 12, "bold"),
                       fg=COLORS['secondary'],
                       bg=COLORS['surface'])
stats_title.pack(pady=10)

# Add some stats info
stats_info = tk.Label(stats_frame,
                      text="Teacher: Original model\nPruned: Compressed models\nStudent: Distilled model\nTFLite: Optimized for mobile",
                      font=("Arial", 10),
                      fg=COLORS['text_muted'],
                      bg=COLORS['surface'],
                      justify="left")
stats_info.pack(pady=5, padx=15)

# Right panel - Results
right_panel = tk.Frame(main_frame, bg=COLORS['bg'])
right_panel.pack(side="right", fill="both", expand=True, padx=(15, 0))

# Results header
results_header = tk.Frame(right_panel, bg=COLORS['surface'], height=50)
results_header.pack(fill="x", pady=(0, 15))

results_title = tk.Label(results_header, text="📈 Prediction Results",
                         font=("Arial", 16, "bold"),
                         fg=COLORS['secondary'],
                         bg=COLORS['surface'])
results_title.pack(side="left", padx=15, pady=10)

# Table container
table_container = tk.Frame(right_panel, bg=COLORS['bg'])
table_container.pack(fill="both", expand=True)

# Table
columns = ("Modèle", "Prédiction", "Confiance", "Temps")
table = ModernTable(table_container, columns=columns, show="headings", height=10)
for col in columns:
    table.heading(col, text=col)
    table.column(col, width=225, anchor="center")

# Scrollbar
scrollbar = ttk.Scrollbar(table_container, orient="vertical", command=table.yview)
table.configure(yscrollcommand=scrollbar.set)

table.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")


# Animation for confidence bars
def animate_confidence(item, confidence):
    def update_bar(value):
        # Add visual indicator based on confidence level
        if confidence > 80:
            indicator = "🟢"
        elif confidence > 60:
            indicator = "🟡"
        else:
            indicator = "🔴"

        table.set(item, column="Confiance", value=f"{indicator} {value:.1f}%")

    # Animate the number
    current = 0

    def step():
        nonlocal current
        if current < confidence:
            current = min(current + 5, confidence)
            update_bar(current)
            table.after(20, step)

    step()


# ================================================
# Fonction de prédiction avec animation
# ================================================
def choisir_image():
    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
    if not path:
        return

    # Show loading animation
    panel_image.config(text="🤖\n\nProcessing...", fg=COLORS['secondary'])
    root.update()

    # Afficher l'image
    img = Image.open(path).convert("RGB")
    img_display = img.resize((300, 300))
    img_tk = ImageTk.PhotoImage(img_display)
    panel_image.config(image=img_tk, text="")
    panel_image.image = img_tk
    label_path.config(text=f"📁 {path.split('/')[-1]}", fg=COLORS['secondary'])

    # Vider le tableau
    for row in table.get_children():
        table.delete(row)

    # Animation de chargement
    results = []

    # Prédire avec chaque modèle keras
    for name, model in keras_models.items():
        classe, conf, ms = predict_keras(model, img)
        results.append(("keras", name, classe, conf, ms))

    # Prédire avec chaque modèle tflite
    for name, interp in tflite_models.items():
        classe, conf, ms = predict_tflite(interp, img)
        results.append(("tflite", name, classe, conf, ms))

    # Find fastest model
    if results:
        min_time = min(r[4] for r in results)

        # Afficher les résultats avec animation
        for i, (_, name, classe, conf, ms) in enumerate(results):
            # Color based on model type
            if "Teacher" in name:
                icon = "👨‍🏫"
            elif "Pruned" in name:
                icon = "✂️"
            elif "Student" in name:
                icon = "🎓"
            else:
                icon = "⚡"

            # Format time display
            time_display = f"{ms:.1f} ms"
            if ms == min_time:
                time_display = f"🏆 {time_display}"

            item = table.insert("", "end",
                                values=(f"{icon} {name}", classe, f"{conf * 100:.1f}%", time_display))

            # Animate confidence
            animate_confidence(item, conf * 100)

    # Show success animation
    panel_image.config(highlightbackground=COLORS['success'], highlightthickness=2)
    root.after(1000, lambda: panel_image.config(highlightthickness=0))


# ================================================
# Footer
# ================================================
footer = tk.Frame(root, bg=COLORS['surface'], height=30)
footer.pack(fill="x", side="bottom")

footer_text = tk.Label(footer,
                       text="⚡ Powered by TensorFlow | Multi-Model Inference | Real-time Comparison",
                       fg=COLORS['text_muted'],
                       bg=COLORS['surface'],
                       font=("Arial", 9))
footer_text.pack(pady=8)

# Run the application
root.mainloop()