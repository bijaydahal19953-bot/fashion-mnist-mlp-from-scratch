import argparse
import csv
import json
from pathlib import Path

from .data import LABEL_NAMES, load_dataset
from .metrics import accuracy, confusion_matrix, per_class_accuracy
from .model import MLP
from .visualize import save_confusion_matrix, save_error_samples, save_weight_grid


def write_metrics(path, metrics):
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def write_per_class(path, confusion):
    acc = per_class_accuracy(confusion)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "accuracy", "total"])
        writer.writeheader()
        for i, value in enumerate(acc):
            writer.writerow(
                {
                    "class_id": i,
                    "class_name": LABEL_NAMES[i],
                    "accuracy": f"{value:.6f}",
                    "total": int(confusion[i].sum()),
                }
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model", default="outputs/best_model.npz")
    parser.add_argument("--out-dir", default="outputs/eval")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    figures_dir = out_dir.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.data_dir)
    model, meta = MLP.load(args.model)
    y_pred = model.predict(dataset["x_test"])
    acc = accuracy(dataset["y_test"], y_pred)
    cm = confusion_matrix(dataset["y_test"], y_pred)

    metrics = {
        "test_accuracy": acc,
        "model": args.model,
        "metadata": meta,
    }
    write_metrics(out_dir / "metrics.json", metrics)
    write_per_class(out_dir / "per_class_accuracy.csv", cm)
    with (out_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred", *range(10)])
        for i, row in enumerate(cm):
            writer.writerow([i, *row.tolist()])

    save_confusion_matrix(cm, figures_dir / "confusion_matrix.png")
    save_weight_grid(model, figures_dir / "first_layer_weights.png")
    save_error_samples(dataset["x_test"], dataset["y_test"], y_pred, figures_dir / "error_samples.png")
    print(f"Test accuracy: {acc:.4f}")
    print(f"Saved evaluation outputs to {out_dir}")


if __name__ == "__main__":
    main()
