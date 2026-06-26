import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import load_dataset
from .metrics import accuracy
from .model import MLP, MLPConfig
from .visualize import plot_history


def batch_indices(n, batch_size, rng):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


def evaluate_loss_acc(model, x, y, weight_decay=0.0, batch_size=2048):
    losses = []
    preds = []
    for start in range(0, len(x), batch_size):
        xb = x[start : start + batch_size]
        yb = y[start : start + batch_size]
        losses.append(model.loss(xb, yb, weight_decay=weight_decay))
        preds.append(np.argmax(model.forward(xb), axis=1))
    pred = np.concatenate(preds)
    return float(np.mean(losses)), accuracy(y, pred)


def write_history(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def train_model(dataset, config, train_args, out_dir, run_name="run"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(train_args["seed"])
    model = MLP(config)
    best_acc = -1.0
    best_epoch = 0
    best_path = out_dir / f"{run_name}_best_model.npz"
    history = []

    for epoch in range(1, train_args["epochs"] + 1):
        lr = train_args["lr"] * (train_args["lr_decay"] ** (epoch - 1))
        for idx in batch_indices(len(dataset["x_train"]), train_args["batch_size"], rng):
            xb = dataset["x_train"][idx]
            yb = dataset["y_train"][idx]
            model.loss(xb, yb, weight_decay=train_args["weight_decay"])
            model.backward(weight_decay=train_args["weight_decay"])
            for _, param, grad in model.params():
                param -= lr * grad

        train_loss, train_acc = evaluate_loss_acc(
            model,
            dataset["x_train"],
            dataset["y_train"],
            weight_decay=train_args["weight_decay"],
        )
        val_loss, val_acc = evaluate_loss_acc(
            model,
            dataset["x_val"],
            dataset["y_val"],
            weight_decay=train_args["weight_decay"],
        )
        row = {
            "epoch": epoch,
            "lr": f"{lr:.8f}",
            "train_loss": f"{train_loss:.6f}",
            "train_acc": f"{train_acc:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_acc": f"{val_acc:.6f}",
        }
        history.append(row)
        print(
            f"{run_name} epoch {epoch:02d}: "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            model.save(
                best_path,
                extra={
                    "best_val_acc": best_acc,
                    "best_epoch": best_epoch,
                    "train_args": train_args,
                },
            )

    history_path = out_dir / f"{run_name}_history.csv"
    write_history(history_path, history)
    return {
        "model_path": str(best_path),
        "history_path": str(history_path),
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "config": {
            "hidden_dims": list(config.hidden_dims),
            "activation": config.activation,
            "seed": config.seed,
        },
        "train_args": train_args,
    }


def search_configs(seed):
    return [
        {"hidden_dims": (128, 64), "activation": "relu", "lr": 0.20, "weight_decay": 0.0001},
        {"hidden_dims": (128, 64), "activation": "relu", "lr": 0.10, "weight_decay": 0.0010},
        {"hidden_dims": (256, 128), "activation": "relu", "lr": 0.10, "weight_decay": 0.0001},
        {"hidden_dims": (128, 64), "activation": "tanh", "lr": 0.10, "weight_decay": 0.0001},
        {"hidden_dims": (256, 64), "activation": "relu", "lr": 0.05, "weight_decay": 0.0005},
    ]


def write_search_results(path, rows):
    path = Path(path)
    fields = ["run", "hidden_dims", "activation", "lr", "weight_decay", "best_epoch", "best_val_acc"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--search-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--lr-decay", type=float, default=0.92)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--hidden-dims", default="128,64")
    parser.add_argument("--activation", default="relu", choices=["relu", "sigmoid", "tanh"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(args.data_dir)

    if args.search:
        search_rows = []
        results = []
        for i, item in enumerate(search_configs(args.seed), 1):
            run_name = f"search_{i}"
            config = MLPConfig(
                hidden_dims=item["hidden_dims"],
                activation=item["activation"],
                seed=args.seed + i,
            )
            train_args = {
                "epochs": args.search_epochs,
                "batch_size": args.batch_size,
                "lr": item["lr"],
                "lr_decay": args.lr_decay,
                "weight_decay": item["weight_decay"],
                "seed": args.seed + i,
            }
            result = train_model(dataset, config, train_args, out_dir / "search_runs", run_name)
            results.append(result)
            search_rows.append(
                {
                    "run": run_name,
                    "hidden_dims": "-".join(map(str, item["hidden_dims"])),
                    "activation": item["activation"],
                    "lr": item["lr"],
                    "weight_decay": item["weight_decay"],
                    "best_epoch": result["best_epoch"],
                    "best_val_acc": f"{result['best_val_acc']:.6f}",
                }
            )
        write_search_results(out_dir / "search_results.csv", search_rows)
        best = max(results, key=lambda r: r["best_val_acc"])
        best_config = best["config"]
        best_train_args = best["train_args"]
        print(f"Best search config: {best_config}, val_acc={best['best_val_acc']:.4f}")
        config = MLPConfig(
            hidden_dims=tuple(best_config["hidden_dims"]),
            activation=best_config["activation"],
            seed=args.seed,
        )
        train_args = {
            **best_train_args,
            "epochs": args.epochs,
            "seed": args.seed,
        }
    else:
        hidden_dims = tuple(int(x.strip()) for x in args.hidden_dims.split(",") if x.strip())
        config = MLPConfig(hidden_dims=hidden_dims, activation=args.activation, seed=args.seed)
        train_args = {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lr_decay": args.lr_decay,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        }

    final = train_model(dataset, config, train_args, out_dir, "best")
    best_path = out_dir / "best_model.npz"
    Path(final["model_path"]).replace(best_path)
    history_path = out_dir / "history_best.csv"
    Path(final["history_path"]).replace(history_path)
    final["model_path"] = str(best_path)
    final["history_path"] = str(history_path)
    (out_dir / "final_result.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    plot_history(history_path, out_dir / "figures")
    print(f"Saved final result to {out_dir / 'final_result.json'}")


if __name__ == "__main__":
    main()
