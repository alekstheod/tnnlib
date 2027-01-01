#!/usr/bin/env python3
"""Tests for the PyTorch/JAX -> tnnlib weights converter (no torch/jax required)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from convert import ConversionError, convert, write_cereal_json


def read_context(doc):
    ctx = doc["context"]
    def vec(arr):
        return np.array([arr[f"value{i}"] for i in range(len(arr))], dtype=np.float32)
    return (
        {int(k.removeprefix("tuple_element")): vec(v) for k, v in ctx["weights"].items()},
        {int(k.removeprefix("tuple_element")): vec(v) for k, v in ctx["biases"].items()},
        ctx["connections"],
    )


def reference_conv2d(x, w, b, stride=(1, 1), padding=(0, 0), dilation=(1, 1)):
    C, H, W = x.shape
    out_c, in_c, kH, kW = w.shape
    Ho = (H + 2 * padding[0] - dilation[0] * (kH - 1) - 1) // stride[0] + 1
    Wo = (W + 2 * padding[1] - dilation[1] * (kW - 1) - 1) // stride[1] + 1
    out = np.zeros((out_c, Ho, Wo))
    for oc in range(out_c):
        for oy in range(Ho):
            for ox in range(Wo):
                acc = float(b[oc])
                for ic in range(in_c):
                    for dy in range(kH):
                        iy = oy * stride[0] - padding[0] + dy * dilation[0]
                        if 0 <= iy < H:
                            for dx in range(kW):
                                ix = ox * stride[1] - padding[1] + dx * dilation[1]
                                if 0 <= ix < W:
                                    acc += x[ic, iy, ix] * w[oc, ic, dy, dx]
                out[oc, oy, ox] = acc
    return out


class ConverterTest(unittest.TestCase):
    def test_mlp_torch_and_jax(self):
        rng = np.random.default_rng(0)
        w1, b1 = rng.normal(size=(4, 3)).astype(np.float32), rng.normal(size=(4,)).astype(np.float32)
        w2, b2 = rng.normal(size=(2, 4)).astype(np.float32), rng.normal(size=(2,)).astype(np.float32)
        spec = {"input_shape": [3], "layers": [
            {"type": "linear", "weight": "l1.weight", "bias": "l1.bias", "activation": "relu"},
            {"type": "linear", "weight": "l2.weight", "bias": "l2.bias", "activation": "softmax"},
        ]}
        weights, biases, conns = self._convert(
            {"l1.weight": w1, "l1.bias": b1, "l2.weight": w2, "l2.bias": b2}, spec
        )
        np.testing.assert_allclose(weights[0], np.zeros(3))
        np.testing.assert_allclose(weights[1], w1.ravel())
        np.testing.assert_allclose(biases[1], b1)
        np.testing.assert_allclose(weights[2], w2.ravel())
        np.testing.assert_allclose(biases[2], b2)
        self.assertEqual(conns, {"value0": []})

        jax_spec = {"layout": "jax", "input_shape": [3], "layers": [
            {"type": "dense", "weight": "l1.kernel", "bias": "l1.bias"},
            {"type": "dense", "weight": "l2.kernel", "bias": "l2.bias"},
        ]}
        weights, _, _ = self._convert(
            {"l1.kernel": w1.T, "l1.bias": b1, "l2.kernel": w2.T, "l2.bias": b2}, jax_spec
        )
        np.testing.assert_allclose(weights[1], w1.ravel())
        np.testing.assert_allclose(weights[2], w2.ravel())

    def test_conv2d_expansion_matches_reference(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 5, 6))
        w, b = rng.normal(size=(3, 2, 3, 2)).astype(np.float32), rng.normal(size=(3,)).astype(np.float32)
        stride, padding, dilation = (2, 1), (1, 0), (1, 2)
        spec = {"input_shape": [2, 5, 6], "layers": [{
            "type": "conv2d", "weight": "c.weight", "bias": "c.bias",
            "kernel": [3, 2], "stride": list(stride), "padding": list(padding),
            "dilation": list(dilation), "activation": "sigmoid",
        }]}
        dense = convert({"c.weight": w, "c.bias": b}, spec)[1]
        expected = reference_conv2d(x, w, b, stride, padding, dilation).ravel()
        np.testing.assert_allclose(
            dense.weights.reshape(dense.size, -1) @ x.ravel() + dense.biases,
            expected, rtol=1e-5, atol=1e-5,
        )

    def test_grouped_conv(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(4, 4, 4))
        w, b = rng.normal(size=(4, 2, 3, 3)).astype(np.float32), rng.normal(size=(4,)).astype(np.float32)
        spec = {"input_shape": [4, 4, 4], "layers": [
            {"type": "conv2d", "weight": "w", "bias": "b", "kernel": [3, 3], "groups": 2}
        ]}
        dense = convert({"w": w, "b": b}, spec)[1]
        out = np.zeros((4, 2, 2))
        for oc in range(4):
            g = oc // 2
            for oy in range(2):
                for ox in range(2):
                    out[oc, oy, ox] = b[oc] + np.sum(
                        x[g * 2 : (g + 1) * 2, oy : oy + 3, ox : ox + 3] * w[oc]
                    )
        np.testing.assert_allclose(
            dense.weights.reshape(dense.size, -1) @ x.ravel() + dense.biases,
            out.ravel(), rtol=1e-5, atol=1e-5,
        )

    def test_maxpool2d_and_avgpool2d(self):
        x = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
        avg = convert({}, {"input_shape": [2, 4, 4], "layers": [
            {"type": "avgpool2d", "kernel": [2, 2], "stride": 2}
        ]})[1]
        np.testing.assert_allclose(
            avg.weights.reshape(8, -1) @ x.ravel(),
            x.reshape(2, 2, 2, 2, 2).mean(axis=(2, 4)).ravel(),
        )
        pool = convert({}, {"input_shape": [1, 4, 4], "layers": [
            {"type": "maxpool2d", "kernel": [1, 2], "stride": 2}
        ]})[1]
        self.assertEqual(pool.size, 4)
        self.assertEqual(pool.inputs, 2)
        with self.assertRaises(ConversionError):
            convert({}, {"input_shape": [2, 4, 4], "layers": [
                {"type": "maxpool2d", "kernel": [2, 2], "stride": 2}
            ]})

    def test_batchnorm_folding(self):
        rng = np.random.default_rng(4)
        w, b = rng.normal(size=(3, 2)).astype(np.float32), rng.normal(size=(3,)).astype(np.float32)
        gamma, beta = rng.uniform(0.5, 2, size=(3,)).astype(np.float32), rng.normal(size=(3,)).astype(np.float32)
        mean, var = rng.normal(size=(3,)).astype(np.float32), rng.uniform(0.1, 2, size=(3,)).astype(np.float32)
        eps = 1e-5
        params = {"lin.weight": w, "lin.bias": b, "bn.weight": gamma, "bn.bias": beta,
                  "bn.running_mean": mean, "bn.running_var": var}
        spec = {"input_shape": [2], "layers": [
            {"type": "linear", "weight": "lin.weight", "bias": "lin.bias"},
            {"type": "batchnorm1d", "gamma": "bn.weight", "beta": "bn.bias",
             "running_mean": "bn.running_mean", "running_var": "bn.running_var", "eps": eps},
            {"type": "activation", "activation": "relu"},
        ]}
        layer = convert(params, spec)[1]
        scale = gamma / np.sqrt(var + eps)
        np.testing.assert_allclose(layer.weights, (scale[:, None] * w).ravel(), rtol=1e-5)
        np.testing.assert_allclose(layer.biases, scale * b + (beta - mean * scale), rtol=1e-5)

    def test_jax_conv_layout(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(1, 4, 4))
        jax_w = rng.normal(size=(3, 3, 1, 1)).astype(np.float32)
        torch_w = np.transpose(jax_w, (3, 2, 0, 1))
        spec = {"layout": "jax", "input_shape": [1, 4, 4], "layers": [
            {"type": "conv2d", "weight": "conv.kernel", "bias": "conv.bias",
             "kernel": [3, 3], "padding": 1}
        ]}
        dense = convert({"conv.kernel": jax_w, "conv.bias": np.array([0.1], np.float32)}, spec)[1]
        expected = reference_conv2d(x, torch_w, np.array([0.1]), padding=(1, 1)).ravel()
        np.testing.assert_allclose(
            dense.weights.reshape(dense.size, -1) @ x.ravel() + dense.biases,
            expected, rtol=1e-5, atol=1e-5,
        )

    def test_cereal_json_structure(self):
        spec = {"input_shape": [2], "layers": [
            {"type": "linear", "weight": "a.weight", "bias": "a.bias"},
            {"type": "linear", "weight": "b.weight", "bias": "b.bias"},
        ]}
        params = {"a.weight": np.eye(2, dtype=np.float32), "a.bias": np.zeros(2, np.float32),
                  "b.weight": np.eye(2, dtype=np.float32), "b.bias": np.zeros(2, np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            write_cereal_json(convert(params, spec), path)
            weights, biases, conns = read_context(json.loads(path.read_text(encoding="utf-8")))
            self.assertEqual(len(weights), 3)
            self.assertEqual(len(biases), 3)
            self.assertEqual(conns, {"value0": []})

    def _convert(self, params, spec):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            write_cereal_json(convert(params, spec), path)
            return read_context(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
