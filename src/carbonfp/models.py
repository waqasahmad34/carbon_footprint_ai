"""The three studied models behind one small interface: fit(x, y) and predict(x).

1. Logistic regression (baseline, linear model)
2. Random forest (tree ensemble)
3. Small convolutional neural network (deep learning), on CPU and optionally on GPU
"""
import warnings

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from torch import nn

# The iteration limit is a fixed part of the protocol, so this warning is expected.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


class CNN:
    """Two convolution blocks followed by two dense layers."""

    def __init__(self, cfg, seed, device):
        torch.manual_seed(seed)
        self.cfg, self.device = cfg, torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        ).to(self.device)

    def _tensor(self, x):
        return torch.tensor(x, device=self.device).view(-1, 1, 28, 28)

    def fit(self, x, y):
        # Start from fresh weights each call, so repeated fits do identical work.
        for layer in self.net:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["cnn_learning_rate"])
        loss_fn, size = nn.CrossEntropyLoss(), self.cfg["cnn_batch_size"]
        images, labels = self._tensor(x), torch.tensor(y, device=self.device)
        self.net.train()
        for _ in range(self.cfg["cnn_epochs"]):
            order = torch.tensor(self.rng.permutation(len(y)), device=self.device)
            for i in range(0, len(y), size):
                batch = order[i:i + size]
                opt.zero_grad()
                loss_fn(self.net(images[batch]), labels[batch]).backward()
                opt.step()
        return self

    @torch.inference_mode()
    def predict(self, x):
        self.net.eval()
        # .cpu() forces the GPU to finish, so the timing covers the real work.
        return self.net(self._tensor(x)).argmax(1).cpu().numpy()


def build(name, cfg, seed):
    if name == "logreg":
        return LogisticRegression(max_iter=cfg["logreg_max_iter"], random_state=seed)
    if name == "forest":
        return RandomForestClassifier(n_estimators=cfg["forest_trees"],
                                      random_state=seed, n_jobs=-1)
    if name == "cnn_cpu":
        return CNN(cfg, seed, "cpu")
    if name == "cnn_gpu":
        return CNN(cfg, seed, "mps")
    raise ValueError(name)


def available_models():
    names = ["logreg", "forest", "cnn_cpu"]
    if torch.backends.mps.is_available():
        names.append("cnn_gpu")
    return names

# Silence a repeated scikit-learn warning; printing it would add energy to the random forest runs.
import warnings
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
