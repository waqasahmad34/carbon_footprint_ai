"""Fashion-MNIST download, integrity checks, cleaning and splitting.

Source : https://github.com/zalandoresearch/fashion-mnist
Licence: MIT
Content: 70,000 greyscale 28x28 images of clothing in 10 balanced classes.
"""
import gzip
import hashlib
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
# MD5 checksums published in the dataset README.
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def _fetch(folder: Path, name: str) -> bytes:
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + name, path)
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != FILES[name]:
        raise RuntimeError(f"Checksum mismatch for {name}. Delete the file and retry.")
    return gzip.decompress(raw)


def load(folder: Path, seed: int):
    """Return (splits, report). Splits are float32 arrays scaled to [0, 1]."""
    tr_x, tr_y, te_x, te_y = (_fetch(folder, n) for n in FILES)
    x_train = np.frombuffer(tr_x, np.uint8, offset=16).reshape(-1, 784)
    y_train = np.frombuffer(tr_y, np.uint8, offset=8).astype(np.int64)
    x_test = np.frombuffer(te_x, np.uint8, offset=16).reshape(-1, 784)
    y_test = np.frombuffer(te_y, np.uint8, offset=8).astype(np.int64)

    # Cleaning: drop repeated training images and any that also occur in the test set.
    test_keys = {row.tobytes() for row in x_test}
    seen, keep, repeated, leaked = set(), [], 0, 0
    for i, row in enumerate(x_train):
        key = row.tobytes()
        if key in test_keys:
            leaked += 1
        elif key in seen:
            repeated += 1
        else:
            seen.add(key)
            keep.append(i)
    x_train, y_train = x_train[keep], y_train[keep]

    # Stratified validation set of 10,000 images. The test set stays untouched.
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=10_000, random_state=seed, stratify=y_train)

    def scale(a):
        return a.astype(np.float32) / 255.0

    splits = {"train": (scale(x_tr), y_tr), "val": (scale(x_val), y_val),
              "test": (scale(x_test), y_test)}
    report = {"source": "https://github.com/zalandoresearch/fashion-mnist", "licence": "MIT",
              "access_date": date.today().isoformat(), "duplicates_removed": repeated,
              "train_test_overlap_removed": leaked, "n_train": len(y_tr),
              "n_val": len(y_val), "n_test": len(y_test)}
    return splits, report
