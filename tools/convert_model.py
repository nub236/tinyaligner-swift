#!/usr/bin/env python3
"""Convert ref/browser/public/model.onnx (TinyAligner) to Core ML (TinyAligner.mlpackage).

Why this path instead of coremltools 5.2's ONNX converter:
- The ONNX file is opset 17 (Unsqueeze/Squeeze take axes as an input), which
  coremltools 5.2's ONNX converter rejects ("object of type 'NoneType' has no len()").
- Even after downgrading the graph to opset 11, coremltools 5.2's GRU converter
  fails on the bidirectional GRU (np.split of a [2, 3H, I] weight tensor).
So we rebuild the same network in PyTorch by reading the ONNX weights, check it
against onnxruntime, and convert the traced PyTorch module with coremltools 9.

Requirements (system Python): onnx, onnxruntime, numpy, torch, coremltools>=7.
Run from TinyAligner/:  python3 tools/convert_model.py
Output: Sources/TinyAligner/Resources/TinyAligner.mlpackage
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
ONNX = ROOT / "ref/browser/public/model.onnx"
OUT = ROOT / "Sources/TinyAligner/Resources/TinyAligner.mlpackage"


class TA(nn.Module):
    """Same graph as TinyAligner (conv x3 -> BiGRU(1 layer, 256) -> linear -> log_softmax)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv1d(40, 64, 3, padding=1),
                                   nn.Conv1d(64, 128, 3, padding=1),
                                   nn.Conv1d(128, 192, 3, stride=2, padding=1)])
        self.gru = nn.GRU(192, 256, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, 258)

    def forward(self, mel):                      # [1, T, 40]
        x = mel.transpose(1, 2)
        for c in self.conv:
            x = F.relu(c(x))
        x = x.transpose(1, 2)
        x, _ = self.gru(x)
        x = self.fc(x)
        x = F.log_softmax(x, dim=-1)
        return x.transpose(0, 1)                 # [T', 1, 258]


def load_weights():
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(ONNX))
    return {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}


def build(w):
    net = TA().eval()
    with torch.no_grad():
        for i, (wc, bc) in enumerate([("onnx::Conv_190", "onnx::Conv_191"),
                                      ("onnx::Conv_193", "onnx::Conv_194"),
                                      ("onnx::Conv_196", "onnx::Conv_197")]):
            net.conv[i].weight.copy_(torch.tensor(w[wc]))
            net.conv[i].bias.copy_(torch.tensor(w[bc]))
        W, R, B = w["onnx::GRU_241"], w["onnx::GRU_242"], w["onnx::GRU_240"]
        H = 256

        # ONNX gate order is [z, r, h]; PyTorch order is [r, z, n].
        def gates(a):
            if len(a) == 6 * H:
                z, r, h, z2, r2, h2 = [a[i * H:(i + 1) * H] for i in range(6)]
                return np.concatenate([r, z, h, r2, z2, h2], 0)
            z, r, h = [a[i * H:(i + 1) * H] for i in range(3)]
            return np.concatenate([r, z, h], 0)

        for d, suf in enumerate(["", "_reverse"]):   # dir 0 = forward, dir 1 = reverse
            getattr(net.gru, "weight_ih_l0" + suf).copy_(torch.tensor(gates(W[d])))
            getattr(net.gru, "weight_hh_l0" + suf).copy_(torch.tensor(gates(R[d])))
            getattr(net.gru, "bias_ih_l0" + suf).copy_(torch.tensor(gates(B[d][:3 * H])))
            getattr(net.gru, "bias_hh_l0" + suf).copy_(torch.tensor(gates(B[d][3 * H:])))
        net.fc.weight.copy_(torch.tensor(w["onnx::MatMul_243"].T))  # ONNX MatMul is [in, out]
        net.fc.bias.copy_(torch.tensor(w["model.fc.bias"]))
    return net


def main():
    w = load_weights()
    net = build(w)

    # Verify PyTorch against the ONNX model on random input.
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    mel = rng.standard_normal((1, 200, 40)).astype(np.float32)
    with torch.no_grad():
        tout = net(torch.tensor(mel))[:, 0, :].numpy()
    ref = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"]).run(None, {"mel": mel})[0]
    print("torch vs onnx max abs diff:", float(np.abs(tout - ref).max()))

    import coremltools as ct
    traced = torch.jit.trace(net, torch.randn(1, 300, 40), strict=False)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="mel", shape=(1, ct.RangeDim(lower_bound=2, upper_bound=100000), 40))],
        outputs=[ct.TensorType(name="log_probs")],
        minimum_deployment_target=ct.target.iOS17,
        compute_units=ct.ComputeUnit.ALL,
        compute_precision=ct.precision.FLOAT32,
        convert_to="mlprogram",
    )
    ml.short_description = "TinyAligner CTC acoustic model (English/Chinese, 258 phones)"
    ml.save(str(OUT))
    print("saved", OUT)

    # Verify Core ML against ONNX.
    m = ct.models.MLModel(str(OUT))
    out = np.squeeze(m.predict({"mel": mel})["log_probs"], axis=1)
    print("coreml vs onnx max abs diff:", float(np.abs(out - ref).max()),
          "argmax match:", float((out.argmax(1) == ref.argmax(1)).mean()))


if __name__ == "__main__":
    main()
