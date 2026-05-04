"""
export_onnx.py — Export a trained ChessNet checkpoint to ONNX.

CLI usage:
    python python/training/export_onnx.py \\
        --ckpt models/checkpoints/midgame_step1000.pt \\
        --out  models/exported/midgame.onnx \\
        --tag  midgame
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import ChessNet, TENSOR_SIZE


def export(ckpt_path: str, out_path: str, tag: str = "midgame") -> None:
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = ChessNet(
        n_filters=ckpt.get("n_filters", 128),
        n_blocks =ckpt.get("n_blocks",  6),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.zeros(1, TENSOR_SIZE)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model, dummy, out_path,
        input_names=["features"],
        output_names=["policy", "value"],
        dynamic_axes={
            "features": {0: "batch"},
            "policy":   {0: "batch"},
            "value":    {0: "batch"},
        },
        opset_version=17,
        dynamo=False,   # force legacy exporter so dynamic_axes is honoured
    )
    print(f"Exported {tag} → {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out",  required=True)
    ap.add_argument("--tag",  default="midgame")
    args = ap.parse_args()
    export(args.ckpt, args.out, args.tag)
