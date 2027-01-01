#!/usr/bin/env python3
"""Convert PyTorch/JAX weights to a tnnlib BPContext cereal JSON file.

Layer types and activations are compile-time C++ templates in tnnlib; this tool
only converts weights/biases into the JSON consumed by nn::bp::BPContext.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ACTIVATIONS = frozenset({"relu", "sigmoid", "tanh", "softmax", "identity", "linear"})


class ConversionError(Exception):
    pass


@dataclass
class Layer:
    weights: np.ndarray
    biases: np.ndarray
    kind: str = "dense"
    size: int = 0
    inputs: int = 0
    activation: str = "identity"
    spatial: Optional[Tuple[int, int, int]] = None


def _pair(v: Any, name: str) -> Tuple[int, int]:
    if isinstance(v, (int, np.integer)):
        return int(v), int(v)
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 2:
        return int(v[0]), int(v[1])
    raise ConversionError(f"{name} must be an int or a pair of ints")


def _flatten(data: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        elif isinstance(v, (np.ndarray, np.generic, int, float)):
            out[key] = np.asarray(v, dtype=np.float32)
    return out


def load_params(path: Path) -> Dict[str, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix in (".pt", ".pth", ".ckpt"):
        try:
            import torch
        except ImportError as exc:
            raise ConversionError("torch is required to read .pt/.pth files") from exc
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, dict):
            obj = obj.state_dict()
        elif "state_dict" in obj:
            obj = obj["state_dict"]
        return {str(k): np.asarray(v.detach().cpu().numpy(), dtype=np.float32) for k, v in obj.items()}
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    if suffix in (".pkl", ".pickle"):
        with path.open("rb") as handle:
            obj = pickle.load(handle)
        if isinstance(obj, dict):
            return _flatten(obj)
    raise ConversionError(f"Unsupported weights file {path}")


def _output_shape(H: int, W: int, k: Tuple[int, int], s: Tuple[int, int],
                  d: Tuple[int, int], pad: Tuple[int, int]) -> Tuple[int, int]:
    Ho = (H + 2 * pad[0] - d[0] * (k[0] - 1) - 1) // s[0] + 1
    Wo = (W + 2 * pad[1] - d[1] * (k[1] - 1) - 1) // s[1] + 1
    if Ho <= 0 or Wo <= 0:
        raise ConversionError("Kernel exceeds input dimensions")
    return Ho, Wo


def _dense_patches(C: int, H: int, W: int, kH: int, kW: int,
                   sy: int, sx: int, py: int, px: int,
                   dy: int, dx: int, Ho: int, Wo: int) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """Return per-output-position (input_col, weight_offset) lists for a 2D window."""
    cols = []
    offsets = []
    for oy in range(Ho):
        for ox in range(Wo):
            row_cols, row_off = [], []
            for dyi in range(kH):
                iy = oy * sy - py + dyi * dy
                if not (0 <= iy < H):
                    continue
                for dxi in range(kW):
                    ix = ox * sx - px + dxi * dx
                    if 0 <= ix < W:
                        row_cols.append(iy * W + ix)
                        row_off.append(dyi * kW + dxi)
            cols.append(row_cols)
            offsets.append(row_off)
    return cols, offsets


def convert(params: Dict[str, np.ndarray], spec: Dict[str, Any]) -> List[Layer]:
    layout = str(spec.get("layout", "torch")).lower()
    if layout not in ("torch", "jax"):
        raise ConversionError(f"Unsupported layout {layout!r}")
    shape = tuple(int(v) for v in spec["input_shape"])
    in_size = int(np.prod(shape))
    layers = [Layer(np.zeros(in_size, np.float32), np.zeros(in_size, np.float32),
                    "input", in_size, 1)]

    def arr(key: Optional[str], name: str) -> Optional[np.ndarray]:
        if key is None:
            return None
        if key not in params:
            raise ConversionError(f"Missing {key!r} for {name}")
        return params[key]

    def append(weights: np.ndarray, bias: Optional[np.ndarray], kind: str,
               activation: Optional[str], spatial: Optional[Tuple[int, int, int]] = None,
               inputs: Optional[int] = None) -> None:
        out = bias.size if bias is not None else weights.shape[0]
        biases = np.zeros(out, np.float32) if bias is None else bias.ravel().astype(np.float32)
        if activation is not None and activation.lower() not in ACTIVATIONS:
            raise ConversionError(f"Unsupported activation {activation!r}")
        layers.append(Layer(np.asarray(weights, np.float32).ravel(), biases, kind,
                            out, int(np.prod(shape)) if inputs is None else inputs,
                            activation or "identity", spatial))

    for entry in spec["layers"]:
        kind = entry["type"].lower()
        act = entry.get("activation")
        if kind in ("linear", "dense"):
            w = arr(entry["weight"], kind)
            if w.ndim != 2:
                raise ConversionError("Linear weight must be 2D")
            if layout == "jax":
                w = w.T
            if w.shape[1] != in_size:
                raise ConversionError(f"Linear expects {w.shape[1]} inputs, got {in_size}")
            append(w, arr(entry.get("bias"), kind), "dense", act)
            shape = (w.shape[0],)
            in_size = w.shape[0]

        elif kind == "conv2d":
            C, H, W = shape
            w = arr(entry["weight"], kind)
            if w.ndim != 4:
                raise ConversionError("Conv2d weight must be 4D")
            if layout == "jax":
                w = np.transpose(w, (3, 2, 0, 1))
            out_c, in_c_g, kH, kW = w.shape
            groups = int(entry.get("groups", 1))
            if in_c_g * groups != C:
                raise ConversionError("Conv2d input channels do not match input shape")
            sy, sx = _pair(entry.get("stride", 1), "stride")
            dy, dx = _pair(entry.get("dilation", 1), "dilation")
            padding = entry.get("padding", 0)
            if isinstance(padding, str):
                if padding.lower() == "valid":
                    py, px = 0, 0
                else:
                    raise ConversionError("Use integer padding instead of 'same'")
            else:
                py, px = _pair(padding, "padding")
            mode = str(entry.get("mode", spec.get("conv_mode", "dense"))).lower()
            if mode not in ("dense", "shared"):
                raise ConversionError(f"Unsupported conv mode {mode!r}")
            if mode == "shared":
                if (dy, dx) != (1, 1) or sy != sx or py != px:
                    raise ConversionError("Shared Conv2d requires dilation 1, uniform stride and padding")
                size = out_c * ((H + 2 * py - kH) // sy + 1) * ((W + 2 * px - kW) // sx + 1)
                w_flat = np.zeros(size * in_c_g * kH * kW, np.float32)
                w_flat[: w.size] = w.ravel()
                bias = arr(entry.get("bias"), kind)
                b_flat = np.zeros(size, np.float32)
                if bias is not None:
                    b_flat[: bias.size] = bias.ravel()
                append(w_flat, b_flat, "conv2d", act, None, in_c_g * kH * kW)
                shape = (out_c, (H + 2 * py - kH) // sy + 1, (W + 2 * px - kW) // sx + 1)
                in_size = int(np.prod(shape))
                continue
            Ho, Wo = _output_shape(H, W, (kH, kW), (sy, sx), (dy, dx), (py, px))
            cols, offsets = _dense_patches(C, H, W, kH, kW, sy, sx, py, px, dy, dx, Ho, Wo)
            M = np.zeros((out_c * Ho * Wo, C * H * W), np.float32)
            out_c_g = out_c // groups
            for oc in range(out_c):
                ch = (oc // out_c_g) * in_c_g
                for oy in range(Ho):
                    for ox in range(Wo):
                        row = (oc * Ho + oy) * Wo + ox
                        idx = oy * Wo + ox
                        for ic in range(in_c_g):
                            for col, off in zip(cols[idx], offsets[idx]):
                                M[row, (ch + ic) * H * W + col] += w[oc, ic, off // kW, off % kW]
            bias = arr(entry.get("bias"), kind)
            b = np.repeat(bias.ravel(), Ho * Wo) if bias is not None else None
            append(M, b, "dense", act, (out_c, Ho, Wo))
            shape = (out_c, Ho, Wo)
            in_size = out_c * Ho * Wo

        elif kind in ("avgpool2d", "maxpool2d"):
            C, H, W = shape
            kH, kW = _pair(entry["kernel"], "kernel")
            sy, sx = _pair(entry.get("stride", 1), "stride")
            py, px = _pair(entry.get("padding", 0), "padding")
            Ho, Wo = _output_shape(H, W, (kH, kW), (sy, sx), (1, 1), (py, px))
            if kind == "maxpool2d":
                if C != 1 or (py, px) != (0, 0) or sy != sx or entry.get("ceil_mode", False):
                    raise ConversionError("Only single-channel unpadded MaxPool2d with uniform stride is supported")
                if (Ho - 1) * sy + kH > H or (Wo - 1) * sx + kW > W:
                    raise ConversionError("MaxPool2d windows must fit inside the input grid")
                size = Ho * Wo
                append(np.zeros(size * kH * kW, np.float32), np.zeros(size, np.float32),
                       kind, act, (1, Ho, Wo), kH * kW)
            else:
                cols, offsets = _dense_patches(C, H, W, kH, kW, sy, sx, py, px, 1, 1, Ho, Wo)
                divisor = kH * kW if entry.get("count_include_pad", True) else None
                M = np.zeros((C * Ho * Wo, C * H * W), np.float32)
                for c in range(C):
                    for oy in range(Ho):
                        for ox in range(Wo):
                            row = (c * Ho + oy) * Wo + ox
                            idx = oy * Wo + ox
                            n = divisor or len(cols[idx])
                            M[row, c * H * W + np.array(cols[idx])] = 1.0 / n
                append(M, np.zeros(C * Ho * Wo, np.float32), kind, act, (C, Ho, Wo))
            shape = (C, Ho, Wo)
            in_size = C * Ho * Wo

        elif kind in ("batchnorm1d", "batchnorm2d"):
            last = layers[-1]
            if len(layers) < 2 or last.kind not in ("dense", "conv", "conv2d", "avgpool2d"):
                raise ConversionError("BatchNorm must follow a linear/conv/pool layer")
            mean = arr(entry["running_mean"], kind).ravel()
            var = arr(entry["running_var"], kind).ravel()
            gamma = arr(entry.get("gamma"), kind)
            beta = arr(entry.get("beta"), kind)
            if gamma is None or beta is None:
                gamma, beta = np.ones_like(mean), np.zeros_like(mean)
            scale = gamma.ravel() / np.sqrt(var + float(entry.get("eps", 1e-5)))
            shift = beta.ravel() - mean * scale
            channels = last.spatial[0] if last.spatial else last.size
            if channels != scale.size:
                raise ConversionError("BatchNorm channel count mismatch")
            spatial = int(np.prod(last.spatial[1:])) if last.spatial else 1
            scale, shift = np.repeat(scale, spatial), np.repeat(shift, spatial)
            last.weights = (last.weights.reshape(last.size, -1) * scale[:, None]).ravel()
            last.biases = last.biases * scale + shift

        elif kind in ("activation", "flatten", "dropout", "identity"):
            if act is not None and act.lower() not in ACTIVATIONS:
                raise ConversionError(f"Unsupported activation {act!r}")
        else:
            raise ConversionError(f"Unsupported layer type {kind!r}")
    return layers


def write_cereal_json(layers: List[Layer], path: Path) -> None:
    def nvp(a: np.ndarray) -> Dict[str, float]:
        return {f"value{i}": float(v) for i, v in enumerate(a)}

    doc = {"context": {
        "weights": {f"tuple_element{i}": nvp(l.weights) for i, l in enumerate(layers)},
        "biases": {f"tuple_element{i}": nvp(l.biases) for i, l in enumerate(layers)},
        "connections": {"value0": []},
    }}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=4) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Convert PyTorch/JAX weights to tnnlib JSON.")
    parser.add_argument("weights", type=Path, help="PyTorch .pt/.pth, JAX .npz/.pkl state dict")
    parser.add_argument("-o", "--output", type=Path, default=Path("perceptron.json"))
    parser.add_argument("--spec", type=Path, required=True, help="JSON spec with input_shape and layers")
    args = parser.parse_args(argv)
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        write_cereal_json(convert(load_params(args.weights), spec), args.output)
    except (ConversionError, ImportError, OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
