#!/usr/bin/env python3
"""Обучить MLP на данных NPUD (numpy, без фреймворков) и сохранить в ONNX.

Модель экспортируется в том же виде, что и из PyTorch: `Gemm(transB=1)` + `Relu`.
Пример:
    python3 tools/train_mlp.py --train data/train.npud --test data/test.npud \
        --hidden 128,64 --epochs 12 --out models/mnist_mlp.onnx
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npud import read_npud  # noqa: E402


def init_params(dims, rng):
    ws, bs = [], []
    for k, n in zip(dims[:-1], dims[1:]):
        ws.append((rng.standard_normal((k, n)) * np.sqrt(2.0 / k)).astype(np.float32))  # He
        bs.append(np.zeros(n, dtype=np.float32))
    return ws, bs


def forward(ws, bs, x):
    acts = [x]
    for i, (w, b) in enumerate(zip(ws, bs)):
        z = acts[-1] @ w + b
        acts.append(np.maximum(z, 0) if i + 1 < len(ws) else z)
    return acts


def accuracy(ws, bs, x, y):
    return float((forward(ws, bs, x)[-1].argmax(1) == y).mean())


def train(x, y, xt, yt, hidden, epochs, batch, lr, seed):
    rng = np.random.default_rng(seed)
    dims = [x.shape[1], *hidden, 10]
    ws, bs = init_params(dims, rng)
    m = [np.zeros_like(p) for p in ws + bs]
    v = [np.zeros_like(p) for p in ws + bs]
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            idx = perm[s : s + batch]
            acts = forward(ws, bs, x[idx])
            logits = acts[-1]
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            d = p
            d[np.arange(len(idx)), y[idx]] -= 1
            d /= len(idx)
            gws, gbs = [None] * len(ws), [None] * len(bs)
            for i in reversed(range(len(ws))):
                gws[i] = acts[i].T @ d
                gbs[i] = d.sum(0)
                if i > 0:
                    d = (d @ ws[i].T) * (acts[i] > 0)
            step += 1
            params = ws + bs
            grads = gws + gbs
            for j, (pp, g) in enumerate(zip(params, grads)):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                mh = m[j] / (1 - 0.9**step)
                vh = v[j] / (1 - 0.999**step)
                pp -= lr * mh / (np.sqrt(vh) + 1e-8)
        print(f"epoch {ep + 1:2d}/{epochs}: train acc {accuracy(ws, bs, x, y):.4f}  test acc {accuracy(ws, bs, xt, yt):.4f}")
    return ws, bs


def export_onnx(ws, bs, path):
    nodes, inits = [], []
    cur = "input"
    for i, (w, b) in enumerate(zip(ws, bs)):
        wn, bn, out = f"fc{i}.weight", f"fc{i}.bias", f"fc{i}_out"
        inits.append(numpy_helper.from_array(np.ascontiguousarray(w.T), wn))  # [n, k], как в PyTorch
        inits.append(numpy_helper.from_array(b, bn))
        nodes.append(helper.make_node("Gemm", [cur, wn, bn], [out], name=f"fc{i}", alpha=1.0, beta=1.0, transB=1))
        cur = out
        if i + 1 < len(ws):
            nodes.append(helper.make_node("Relu", [cur], [f"relu{i}_out"], name=f"relu{i}"))
            cur = f"relu{i}_out"
    graph = helper.make_graph(
        nodes,
        "mlp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", ws[0].shape[0]])],
        [helper.make_tensor_value_info(cur, TensorProto.FLOAT, ["N", ws[-1].shape[1]])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    onnx.save(model, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="data/train.npud")
    ap.add_argument("--test", default="data/test.npud")
    ap.add_argument("--hidden", default="128,64")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/mnist_mlp.onnx")
    a = ap.parse_args()

    x, y = read_npud(a.train)
    xt, yt = read_npud(a.test)
    hidden = [int(h) for h in a.hidden.split(",") if h]
    ws, bs = train(x, y.astype(np.int64), xt, yt.astype(np.int64), hidden, a.epochs, a.batch, a.lr, a.seed)
    export_onnx(ws, bs, a.out)
    print(f"saved {a.out}: float32 test accuracy {accuracy(ws, bs, xt, yt.astype(np.int64)):.4f}")


if __name__ == "__main__":
    main()
