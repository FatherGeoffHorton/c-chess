"""
export_onnx.py — Export a trained ChessNet to ONNX.

Usage:
    python -m python.training.export_onnx --ckpt models/checkpoints/midgame_step1000.pt \
                                           --out  models/exported/midgame.onnx \
                                           --tag  midgame
"""
import argparse
from pathlib import Path

import torch

from python.training.model import ChessNet, TENSOR_SIZE


def export(ckpt_path: str, out_path: str, tag: str = "midgame"):
    model = ChessNet()
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.zeros(1, TENSOR_SIZE)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["features"],
        output_names=["policy", "value"],
        dynamic_axes={"features": {0: "batch"}, "policy": {0: "batch"}, "value": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported {tag} → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out",  required=True)
    p.add_argument("--tag",  default="midgame")
    args = p.parse_args()
    export(args.ckpt, args.out, args.tag)
