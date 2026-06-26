import argparse
import gzip
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np


FASHION_MNIST_URLS = {
    "train_images": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz",
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz",
    ],
    "train_labels": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz",
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz",
    ],
    "test_images": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz",
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz",
    ],
    "test_labels": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-labels-idx1-ubyte.gz",
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz",
    ],
}

EXPECTED_GZ_BYTES = {
    "train-images-idx3-ubyte.gz": 26421880,
    "train-labels-idx1-ubyte.gz": 29515,
    "t10k-images-idx3-ubyte.gz": 4422102,
    "t10k-labels-idx1-ubyte.gz": 5148,
}

LABEL_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def download_file(urls, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    expected = EXPECTED_GZ_BYTES.get(out_path.name)
    if out_path.exists() and out_path.stat().st_size > 0:
        if expected is not None and out_path.stat().st_size != expected:
            print(f"Removing incomplete file {out_path.name}: {out_path.stat().st_size} != {expected}")
            out_path.unlink()
        else:
            return out_path
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    last_error = None
    for url in urls:
        for attempt in range(1, 4):
            tmp_path = out_path.with_suffix(out_path.suffix + ".part")
            try:
                print(f"Downloading {url} (attempt {attempt})")
                with urllib.request.urlopen(url, timeout=90) as response, tmp_path.open("wb") as f:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                if expected is not None and tmp_path.stat().st_size != expected:
                    raise IOError(f"size mismatch: {tmp_path.stat().st_size} != {expected}")
                tmp_path.replace(out_path)
                return out_path
            except Exception as exc:
                last_error = exc
                if tmp_path.exists():
                    tmp_path.unlink()
                print(f"Download failed: {exc}")
    raise RuntimeError(f"Could not download {out_path.name}: {last_error}")


def parse_idx_images(path):
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected image magic number {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(count, rows, cols)


def parse_idx_labels(path):
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected label magic number {magic}")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    if len(labels) != count:
        raise ValueError("Label count mismatch")
    return labels.astype(np.int64)


def prepare_dataset(data_dir, val_size=10000, seed=42):
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    cache_path = data_dir / "fashion_mnist_prepared.npz"
    meta_path = data_dir / "dataset_meta.json"
    if cache_path.exists():
        return cache_path

    paths = {}
    for key, urls in FASHION_MNIST_URLS.items():
        paths[key] = download_file(urls, raw_dir / Path(urls[0]).name)

    x_train_full = parse_idx_images(paths["train_images"])
    y_train_full = parse_idx_labels(paths["train_labels"])
    x_test = parse_idx_images(paths["test_images"])
    y_test = parse_idx_labels(paths["test_labels"])

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x_train_full))
    val_idx = order[:val_size]
    train_idx = order[val_size:]

    x_train = x_train_full[train_idx]
    y_train = y_train_full[train_idx]
    x_val = x_train_full[val_idx]
    y_val = y_train_full[val_idx]

    np.savez_compressed(
        cache_path,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
    )
    meta_path.write_text(
        json.dumps(
            {
                "train_size": int(len(x_train)),
                "val_size": int(len(x_val)),
                "test_size": int(len(x_test)),
                "seed": seed,
                "label_names": LABEL_NAMES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cache_path


def load_dataset(data_dir):
    cache_path = prepare_dataset(data_dir)
    data = np.load(cache_path)
    result = {}
    for split in ["train", "val", "test"]:
        x = data[f"x_{split}"].astype(np.float32).reshape(-1, 784) / 255.0
        y = data[f"y_{split}"].astype(np.int64)
        result[f"x_{split}"] = x
        result[f"y_{split}"] = y
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--val-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cache = prepare_dataset(args.data_dir, args.val_size, args.seed)
    print(f"Prepared dataset: {cache}")


if __name__ == "__main__":
    main()
