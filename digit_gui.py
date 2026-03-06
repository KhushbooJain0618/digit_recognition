import tkinter as tk
from PIL import Image, ImageDraw, ImageOps, ImageTk
import numpy as np
import tensorflow as tf
import cv2

import ttkbootstrap as tb
from ttkbootstrap.constants import *

# -------------------------------
# Load CNN model
# -------------------------------
MODEL_PATH = "cnn_mnist_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# If your model expects inverted colors, set True
INVERT_FOR_MODEL = False

# Drawing config
CANVAS_W, CANVAS_H = 320, 320
PEN_WIDTH = 16

# -------------------------------
# Preprocess: Tkinter PIL -> MNIST-like (28x28)
# -------------------------------
def preprocess_for_mnist(pil_img):
    img = np.array(pil_img).astype(np.uint8)
    img = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY)[1]

    coords = cv2.findNonZero(img)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    digit = img[y:y+h, x:x+w]

    size = max(w, h)
    pad_x = (size - w) // 2
    pad_y = (size - h) // 2
    digit_sq = cv2.copyMakeBorder(
        digit,
        pad_y, size - h - pad_y,
        pad_x, size - w - pad_x,
        cv2.BORDER_CONSTANT,
        value=0
    )

    digit_20 = cv2.resize(digit_sq, (20, 20), interpolation=cv2.INTER_AREA)
    digit_28 = cv2.copyMakeBorder(digit_20, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)

    x_in = digit_28.astype("float32") / 255.0
    x_in = x_in.reshape(1, 28, 28, 1)

    if INVERT_FOR_MODEL:
        x_in = 1.0 - x_in

    return x_in, digit_28

# -------------------------------
# App UI
# -------------------------------
app = tb.Window(themename="darkly")  # try: "cosmo", "flatly", "superhero", "darkly"
app.title("Handwritten Digit Recognition")
app.geometry("980x640")
app.minsize(920, 600)

# Layout: Left (draw) | Right (results)
root = tb.Frame(app, padding=20)
root.pack(fill=BOTH, expand=True)

root.columnconfigure(0, weight=3)
root.columnconfigure(1, weight=2)
root.rowconfigure(0, weight=1)

# Header
header = tb.Frame(root)
header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 15))
title = tb.Label(header, text="Handwritten Digit Recognition", font=("Segoe UI", 22, "bold"))
title.pack(side=LEFT)
subtitle = tb.Label(
    header,
    text="Draw a digit → Predict → See confidence + probabilities",
    font=("Segoe UI", 11),
    bootstyle="secondary"
)
subtitle.pack(side=LEFT, padx=14)

# -------------------------------
# LEFT PANEL: Drawing
# -------------------------------
left = tb.Labelframe(root, text="Draw", padding=18, bootstyle="primary")
left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
left.rowconfigure(0, weight=1)
left.columnconfigure(0, weight=1)

canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H, bg="#0b0f14", highlightthickness=0, cursor="cross")
canvas.grid(row=0, column=0, sticky="n", pady=(0, 14))

# PIL buffer for model
image_buf = Image.new("L", (CANVAS_W, CANVAS_H), 0)
draw = ImageDraw.Draw(image_buf)

last_x, last_y = None, None

def start_draw(e):
    global last_x, last_y
    last_x, last_y = e.x, e.y

def draw_motion(e):
    global last_x, last_y
    x, y = e.x, e.y
    if last_x is None:
        last_x, last_y = x, y
        return

    canvas.create_line(
        last_x, last_y, x, y,
        fill="#ffffff", width=PEN_WIDTH,
        capstyle=tk.ROUND, smooth=True
    )
    draw.line([last_x, last_y, x, y], fill=255, width=PEN_WIDTH)

    last_x, last_y = x, y

def stop_draw(e):
    global last_x, last_y
    last_x, last_y = None, None

canvas.bind("<ButtonPress-1>", start_draw)
canvas.bind("<B1-Motion>", draw_motion)
canvas.bind("<ButtonRelease-1>", stop_draw)

# Controls row
controls = tb.Frame(left)
controls.grid(row=1, column=0, sticky="ew")
controls.columnconfigure(0, weight=1)

brush_label = tb.Label(controls, text="Brush size", font=("Segoe UI", 10))
brush_label.grid(row=0, column=0, sticky="w")

def on_brush_change(v):
    global PEN_WIDTH
    PEN_WIDTH = int(float(v))

brush = tb.Scale(controls, from_=8, to=26, value=PEN_WIDTH, command=on_brush_change, bootstyle="info")
brush.grid(row=1, column=0, sticky="ew", pady=(6, 10))

btnrow = tb.Frame(controls)
btnrow.grid(row=2, column=0, sticky="ew", pady=(4, 0))
btnrow.columnconfigure((0, 1, 2), weight=1)

# -------------------------------
# RIGHT PANEL: Results
# -------------------------------
right = tb.Labelframe(root, text="Prediction", padding=18, bootstyle="success")
right.grid(row=1, column=1, sticky="nsew")
right.rowconfigure(3, weight=1)
right.columnconfigure(0, weight=1)

pred_big = tb.Label(right, text="—", font=("Segoe UI", 72, "bold"), bootstyle="success")
pred_big.grid(row=0, column=0, sticky="w")

conf_text = tb.Label(right, text="Confidence: —", font=("Segoe UI", 12), bootstyle="secondary")
conf_text.grid(row=1, column=0, sticky="w", pady=(0, 10))

# Preview of 28x28 input (scaled up)
preview_frame = tb.Frame(right)
preview_frame.grid(row=2, column=0, sticky="ew", pady=(0, 12))
preview_label_title = tb.Label(preview_frame, text="Model sees (28×28)", font=("Segoe UI", 11, "bold"))
preview_label_title.pack(side=LEFT)

preview_img_label = tb.Label(right)
preview_img_label.grid(row=2, column=0, sticky="e", pady=(0, 12))

# Probabilities bars
bars_frame = tb.Frame(right)
bars_frame.grid(row=3, column=0, sticky="nsew")
bars_frame.columnconfigure(1, weight=1)

bar_widgets = []
for d in range(10):
    lbl = tb.Label(bars_frame, text=str(d), font=("Segoe UI", 11, "bold"))
    lbl.grid(row=d, column=0, sticky="w", padx=(0, 10), pady=4)

    pb = tb.Progressbar(bars_frame, maximum=100, value=0, bootstyle="success-striped")
    pb.grid(row=d, column=1, sticky="ew", pady=4)

    val = tb.Label(bars_frame, text="0.00", font=("Segoe UI", 10), bootstyle="secondary")
    val.grid(row=d, column=2, sticky="e", padx=(10, 0), pady=4)

    bar_widgets.append((pb, val))

status = tb.Label(app, text="Tip: draw centered & not too small. Try brush 14–18.", anchor="w",
                  font=("Segoe UI", 10), bootstyle="secondary")
status.pack(fill="x", padx=20, pady=(0, 12))

# -------------------------------
# Actions
# -------------------------------
def clear():
    canvas.delete("all")
    draw.rectangle([0, 0, CANVAS_W, CANVAS_H], fill=0)
    pred_big.config(text="—")
    conf_text.config(text="Confidence: —")
    for pb, val in bar_widgets:
        pb["value"] = 0
        val.config(text="0.00")
    preview_img_label.config(image="")
    status.config(text="Cleared. Draw a digit and click Predict.")

def predict():
    processed = preprocess_for_mnist(image_buf)
    if processed is None:
        status.config(text="Nothing drawn. Please draw a digit first.")
        return

    x_in, digit_28 = processed
    pred = model.predict(x_in, verbose=0)[0]

    digit = int(np.argmax(pred))
    conf = float(np.max(pred))

    pred_big.config(text=str(digit))
    conf_text.config(text=f"Confidence: {conf:.2f}")

    # Update bars
    for i, (pb, val) in enumerate(bar_widgets):
        pb["value"] = float(pred[i] * 100.0)
        val.config(text=f"{pred[i]:.2f}")

    # Preview image (show what model sees)
    img = Image.fromarray(digit_28)
    img = img.resize((112, 112), resample=Image.NEAREST)
    img_tk = ImageTk.PhotoImage(img)
    preview_img_label.image = img_tk
    preview_img_label.config(image=img_tk)

    status.config(text=f"Predicted {digit} with confidence {conf:.2f}. (Top3: {np.argsort(pred)[-3:][::-1].tolist()})")

btn_clear = tb.Button(btnrow, text="Clear", command=clear, bootstyle="secondary", width=14)
btn_clear.grid(row=0, column=0, padx=6)

btn_predict = tb.Button(btnrow, text="Predict", command=predict, bootstyle="success", width=14)
btn_predict.grid(row=0, column=1, padx=6)

btn_quit = tb.Button(btnrow, text="Exit", command=app.destroy, bootstyle="danger-outline", width=14)
btn_quit.grid(row=0, column=2, padx=6)

app.mainloop()