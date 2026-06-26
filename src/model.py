import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class MLPConfig:
    input_dim: int = 784
    hidden_dims: tuple = (128, 64)
    output_dim: int = 10
    activation: str = "relu"
    seed: int = 42


class Linear:
    def __init__(self, in_dim, out_dim, rng, name, scale="he"):
        if scale == "he":
            std = np.sqrt(2.0 / in_dim)
        else:
            std = np.sqrt(1.0 / in_dim)
        self.name = name
        self.w = (rng.normal(0.0, std, size=(in_dim, out_dim))).astype(np.float32)
        self.b = np.zeros(out_dim, dtype=np.float32)
        self.x = None
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, grad):
        self.dw = self.x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.w.T

    def params(self):
        return [(f"{self.name}.w", self.w, self.dw), (f"{self.name}.b", self.b, self.db)]


class Activation:
    def __init__(self, kind):
        if kind not in {"relu", "sigmoid", "tanh"}:
            raise ValueError(f"Unsupported activation: {kind}")
        self.kind = kind
        self.out = None

    def forward(self, x):
        if self.kind == "relu":
            self.out = np.maximum(x, 0.0)
        elif self.kind == "sigmoid":
            self.out = 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
        else:
            self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        if self.kind == "relu":
            return grad * (self.out > 0)
        if self.kind == "sigmoid":
            return grad * self.out * (1.0 - self.out)
        return grad * (1.0 - self.out * self.out)


class SoftmaxCrossEntropy:
    def __init__(self):
        self.probs = None
        self.labels = None

    def forward(self, logits, labels):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        self.probs = exp / exp.sum(axis=1, keepdims=True)
        self.labels = labels
        losses = -np.log(self.probs[np.arange(len(labels)), labels] + 1e-12)
        return float(losses.mean())

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(len(self.labels)), self.labels] -= 1.0
        return grad / max(1, len(self.labels))


class MLP:
    def __init__(self, config):
        self.config = config
        rng = np.random.default_rng(config.seed)
        dims = [config.input_dim, *config.hidden_dims, config.output_dim]
        self.layers = []
        for i in range(len(dims) - 1):
            scale = "he" if config.activation == "relu" else "xavier"
            self.layers.append(Linear(dims[i], dims[i + 1], rng, f"linear{i + 1}", scale=scale))
            if i < len(dims) - 2:
                self.layers.append(Activation(config.activation))
        self.loss_fn = SoftmaxCrossEntropy()

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def loss(self, x, y, weight_decay=0.0):
        logits = self.forward(x)
        data_loss = self.loss_fn.forward(logits, y)
        reg_loss = 0.0
        if weight_decay:
            for _, p, _ in self.params():
                if p.ndim == 2:
                    reg_loss += 0.5 * weight_decay * float(np.sum(p * p))
        return data_loss + reg_loss

    def backward(self, weight_decay=0.0):
        grad = self.loss_fn.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        if weight_decay:
            for _, p, g in self.params():
                if p.ndim == 2:
                    g += weight_decay * p

    def predict(self, x, batch_size=1024):
        preds = []
        for start in range(0, len(x), batch_size):
            logits = self.forward(x[start : start + batch_size])
            preds.append(np.argmax(logits, axis=1))
        return np.concatenate(preds)

    def params(self):
        result = []
        for layer in self.layers:
            if hasattr(layer, "params"):
                result.extend(layer.params())
        return result

    def save(self, path, extra=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name.replace(".", "_"): p for name, p, _ in self.params()}
        meta = {"config": asdict(self.config), "extra": extra or {}}
        arrays["metadata_json"] = np.array(json.dumps(meta), dtype=object)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        meta = json.loads(str(data["metadata_json"].item()))
        config_data = meta["config"]
        config_data["hidden_dims"] = tuple(config_data["hidden_dims"])
        model = cls(MLPConfig(**config_data))
        for name, p, _ in model.params():
            p[...] = data[name.replace(".", "_")]
        return model, meta
