import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageTk
import numpy as np
from tensorflow import keras

# Try loading model
try:
    model = keras.models.load_model("digit_model.h5")
except:
    messagebox.showerror("Error", "Model file 'digit_model.h5' not found. Please train first.")
    exit()

# Canvas settings
width, height = 300, 300
white = (255, 255, 255)

def predict_digit():
    # Preprocess image
    img = image.resize((28,28)).convert('L')
    img_array = np.array(img) / 255.0
    img_array = 1 - img_array
    img_array = img_array.reshape(1,28,28,1)

    # Predict
    prediction = model.predict(img_array)[0]
    top_indices = prediction.argsort()[-3:][::-1]  # top 3 predictions

    # Show top-3 predictions
    result_text = ""
    for i, idx in enumerate(top_indices):
        result_text += f"{i+1}. Digit {idx} ({prediction[idx]*100:.2f}% confidence)\n"
    result_label.config(text=result_text, foreground="blue", font=("Arial", 12, "bold"))

    # Show preview of 28x28 image (scaled up for clarity)
    preview_img = Image.fromarray((img_array.reshape(28,28)*255).astype(np.uint8))
    preview_img = preview_img.resize((200,200), Image.NEAREST)  # bigger preview
    preview_tk = ImageTk.PhotoImage(preview_img)
    preview_label.config(image=preview_tk)
    preview_label.image = preview_tk

def draw(event):
    size = brush_size.get()
    x1, y1 = (event.x - size), (event.y - size)
    x2, y2 = (event.x + size), (event.y + size)
    canvas.create_oval(x1, y1, x2, y2, fill='black')
    draw_image.ellipse([x1,y1,x2,y2], fill='black')

def clear():
    canvas.delete("all")
    draw_image.rectangle([0,0,width,height], fill='white')
    result_label.config(text="Draw a digit and click Predict")
    preview_label.config(image="")

# Tkinter setup
root = tk.Tk()
root.title("Advanced Digit Recognizer")
root.geometry("550x700")
root.resizable(False, False)

title_label = tk.Label(root, text="Digit Recognition System", font=("Arial", 16, "bold"))
title_label.pack(pady=10)

canvas = tk.Canvas(root, width=width, height=height, bg='white', relief="solid", borderwidth=2)
canvas.pack(pady=10)
canvas.bind("<B1-Motion>", draw)

image = Image.new("RGB", (width,height), white)
draw_image = ImageDraw.Draw(image)

# Brush size slider
brush_size = tk.IntVar(value=10)
slider = ttk.Scale(root, from_=5, to=20, orient="horizontal", variable=brush_size)
slider.pack(pady=5)
tk.Label(root, text="Brush Size").pack()

# Buttons
btn_frame = tk.Frame(root)
btn_frame.pack(pady=10)

predict_btn = ttk.Button(btn_frame, text="Predict", command=predict_digit)
predict_btn.grid(row=0, column=0, padx=10)

clear_btn = ttk.Button(btn_frame, text="Clear", command=clear)
clear_btn.grid(row=0, column=1, padx=10)

# Result label
result_label = tk.Label(root, text="Draw a digit and click Predict", font=("Arial", 12))
result_label.pack(pady=20)

# Preview panel with label
preview_frame = tk.Frame(root)
preview_frame.pack(pady=10)

tk.Label(preview_frame, text="Model Input (28x28)", font=("Arial", 12, "italic")).pack()
preview_label = tk.Label(preview_frame)
preview_label.pack()

root.mainloop()
