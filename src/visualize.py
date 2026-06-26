import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import LABEL_NAMES


def _font(size=16):
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _line_chart(series, labels, title, y_label, out_path, width=1000, height=620):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = _font(28)
    body_font = _font(18)
    small_font = _font(14)
    margin_l, margin_t, margin_r, margin_b = 95, 80, 40, 90
    x0, y0 = margin_l, height - margin_b
    x1, y1 = width - margin_r, margin_t
    draw.text((margin_l, 24), title, fill=(20, 20, 20), font=title_font)
    draw.line((x0, y0, x1, y0), fill=(40, 40, 40), width=2)
    draw.line((x0, y0, x0, y1), fill=(40, 40, 40), width=2)
    all_values = [v for values in series for v in values if np.isfinite(v)]
    ymin = min(all_values) if all_values else 0.0
    ymax = max(all_values) if all_values else 1.0
    if abs(ymax - ymin) < 1e-9:
        ymax = ymin + 1.0
    pad = (ymax - ymin) * 0.08
    ymin -= pad
    ymax += pad
    colors = [(35, 105, 180), (215, 90, 45), (40, 150, 95), (130, 80, 170)]
    max_len = max(len(values) for values in series)
    for tick in range(6):
        y = y0 - tick * (y0 - y1) / 5
        val = ymin + tick * (ymax - ymin) / 5
        draw.line((x0 - 5, y, x1, y), fill=(225, 225, 225), width=1)
        draw.text((10, y - 9), f"{val:.3f}", fill=(80, 80, 80), font=small_font)
    for idx, values in enumerate(series):
        pts = []
        for i, val in enumerate(values):
            x = x0 + (x1 - x0) * (i / max(1, max_len - 1))
            y = y0 - (y0 - y1) * ((val - ymin) / (ymax - ymin))
            pts.append((x, y))
        if len(pts) >= 2:
            draw.line(pts, fill=colors[idx % len(colors)], width=4)
        for x, y in pts:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colors[idx % len(colors)])
        lx = x0 + 20 + idx * 210
        ly = height - 48
        draw.rectangle((lx, ly, lx + 24, ly + 12), fill=colors[idx % len(colors)])
        draw.text((lx + 32, ly - 5), labels[idx], fill=(30, 30, 30), font=body_font)
    draw.text(((x0 + x1) / 2 - 36, height - 28), "Epoch", fill=(50, 50, 50), font=body_font)
    draw.text((12, margin_t - 38), y_label, fill=(50, 50, 50), font=body_font)
    img.save(out_path)


def plot_history(history_csv, out_dir):
    rows = []
    with open(history_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    train_loss = [float(r["train_loss"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]
    val_acc = [float(r["val_acc"]) for r in rows]
    out_dir = Path(out_dir)
    _line_chart(
        [train_loss, val_loss],
        ["Train loss", "Validation loss"],
        "Loss Curves",
        "Loss",
        out_dir / "loss_curves.png",
    )
    _line_chart(
        [val_acc],
        ["Validation accuracy"],
        "Validation Accuracy",
        "Accuracy",
        out_dir / "val_accuracy.png",
    )


def save_confusion_matrix(matrix, out_path):
    cell = 64
    label_w = 165
    top_h = 100
    width = label_w + cell * 10 + 40
    height = top_h + cell * 10 + 70
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = _font(24)
    small_font = _font(12)
    draw.text((label_w, 28), "Confusion Matrix (rows=true, columns=predicted)", fill=(25, 25, 25), font=title_font)
    vmax = max(1, int(matrix.max()))
    for i, name in enumerate(LABEL_NAMES):
        draw.text((12, top_h + i * cell + 22), name[:18], fill=(40, 40, 40), font=small_font)
        draw.text((label_w + i * cell + 10, top_h - 25), str(i), fill=(40, 40, 40), font=small_font)
    for r in range(10):
        for c in range(10):
            value = int(matrix[r, c])
            shade = int(255 - 205 * (value / vmax))
            fill = (shade, shade + 10 if shade < 245 else 255, 255)
            x = label_w + c * cell
            y = top_h + r * cell
            draw.rectangle((x, y, x + cell, y + cell), fill=fill, outline=(210, 210, 210))
            draw.text((x + 8, y + 22), str(value), fill=(20, 20, 20), font=small_font)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def save_weight_grid(model, out_path, max_units=64):
    first = next(layer for layer in model.layers if hasattr(layer, "w"))
    norms = np.linalg.norm(first.w, axis=0)
    chosen = np.argsort(norms)[::-1][:max_units]
    weights = first.w[:, chosen].T.reshape(-1, 28, 28)
    count = len(weights)
    cols = 8
    rows = int(np.ceil(count / cols))
    scale = 4
    pad = 4
    img = Image.new("RGB", (cols * (28 * scale + pad) + pad, rows * (28 * scale + pad) + pad), "white")
    for idx, w in enumerate(weights):
        bound = max(float(np.max(np.abs(w))), 1e-8)
        w = (w / bound + 1.0) * 0.5
        tile = Image.fromarray((np.clip(w, 0, 1) * 255).astype(np.uint8), mode="L").resize((28 * scale, 28 * scale))
        x = pad + (idx % cols) * (28 * scale + pad)
        y = pad + (idx // cols) * (28 * scale + pad)
        img.paste(tile.convert("RGB"), (x, y))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def save_error_samples(x, y_true, y_pred, out_path, max_samples=24):
    wrong = np.where(y_true != y_pred)[0][:max_samples]
    cols = 6
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    scale = 5
    cell_w, cell_h = 150, 175
    img = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(img)
    small_font = _font(13)
    for n, idx in enumerate(wrong):
        im = Image.fromarray((x[idx].reshape(28, 28) * 255).astype(np.uint8), mode="L")
        im = im.resize((28 * scale, 28 * scale))
        x0 = (n % cols) * cell_w + 5
        y0 = (n // cols) * cell_h + 5
        img.paste(im.convert("RGB"), (x0, y0))
        text = f"T: {LABEL_NAMES[int(y_true[idx])]}\nP: {LABEL_NAMES[int(y_pred[idx])]}"
        draw.text((x0, y0 + 28 * scale + 5), text, fill=(30, 30, 30), font=small_font)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
