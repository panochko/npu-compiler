#!/usr/bin/env python3
"""Подготовка наборов данных для компилятора: MNIST -> data/train.npud, data/test.npud.

Источники:

  --source mnist --mnist-dir DIR   папка с четырьмя стандартными файлами MNIST
                                   (train-images-idx3-ubyte[.gz], train-labels-idx1-ubyte[.gz],
                                    t10k-images-idx3-ubyte[.gz], t10k-labels-idx1-ubyte[.gz])
  --source mnist --download        скачать эти файлы с зеркал (нужен доступ в интернет)
  --source digits                  офлайн-набор 8x8 из scikit-learn (1797 цифр), ТОЛЬКО для
                                   быстрой проверки конвейера без сети; это не MNIST

Пиксели нормируются в [0, 1].
"""
import argparse
import gzip
import os
import struct
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npud import write_npud  # noqa: E402

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]
FILES = {
    "train_x": "train-images-idx3-ubyte",
    "train_y": "train-labels-idx1-ubyte",
    "test_x": "t10k-images-idx3-ubyte",
    "test_y": "t10k-labels-idx1-ubyte",
}


def open_idx(directory, stem):
    for name in (stem + ".gz", stem):
        p = os.path.join(directory, name)
        if os.path.exists(p):
            return (gzip.open if p.endswith(".gz") else open)(p, "rb").read()
    raise FileNotFoundError(f"{stem}[.gz] not found in {directory}")


def parse_images(buf):
    magic, n, rows, cols = struct.unpack_from(">IIII", buf, 0)
    assert magic == 2051, f"bad image magic {magic}"
    return np.frombuffer(buf, dtype=np.uint8, offset=16).reshape(n, rows * cols)


def parse_labels(buf):
    magic, n = struct.unpack_from(">II", buf, 0)
    assert magic == 2049, f"bad label magic {magic}"
    return np.frombuffer(buf, dtype=np.uint8, offset=8)[:n]


def download(directory):
    os.makedirs(directory, exist_ok=True)
    for stem in FILES.values():
        target = os.path.join(directory, stem + ".gz")
        if os.path.exists(target):
            continue
        for base in MIRRORS:
            try:
                print(f"downloading {base}{stem}.gz")
                urllib.request.urlretrieve(base + stem + ".gz", target)
                break
            except Exception as e:  # noqa: BLE001
                print(f"  failed: {e}")
        else:
            sys.exit(f"could not download {stem}.gz from any mirror; download MNIST manually and use --mnist-dir")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["mnist", "digits"], default="mnist")
    ap.add_argument("--mnist-dir", default="data/mnist")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.source == "digits":
        from sklearn.datasets import load_digits

        d = load_digits()
        x = (d.data / 16.0).astype(np.float32)
        y = d.target.astype(np.uint8)
        idx = np.random.default_rng(0).permutation(len(x))
        x, y = x[idx], y[idx]
        cut = int(len(x) * 0.8)
        tr, te = (x[:cut], y[:cut]), (x[cut:], y[cut:])
        print("NOTE: sklearn 'digits' (8x8) is NOT MNIST; use --source mnist for the real dataset")
    else:
        if a.download:
            download(a.mnist_dir)
        tr = (parse_images(open_idx(a.mnist_dir, FILES["train_x"])) / 255.0, parse_labels(open_idx(a.mnist_dir, FILES["train_y"])))
        te = (parse_images(open_idx(a.mnist_dir, FILES["test_x"])) / 255.0, parse_labels(open_idx(a.mnist_dir, FILES["test_y"])))

    write_npud(os.path.join(a.out, "train.npud"), *tr)
    write_npud(os.path.join(a.out, "test.npud"), *te)
    print(f"train: {len(tr[1])} samples, dim {tr[0].shape[1]};  test: {len(te[1])} samples")


if __name__ == "__main__":
    main()
