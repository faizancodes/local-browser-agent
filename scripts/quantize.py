#!/usr/bin/env python3
"""
Custom MLX model quantizer for local-browser-agent on Apple Silicon.

Examples:
  .venv/bin/python scripts/quantize.py openbmb/MiniCPM5-15B-A2.5B --bits 4 --out models/minicpm5-15b-4bit
  .venv/bin/python scripts/quantize.py Qwen/Qwen3.5-9B --bits 4 --out models/qwen3.5-9b-4bit
  .venv/bin/python scripts/quantize.py nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --bits mixed_3_4 --out models/nemotron-30b-m34
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Quantize a Hugging Face model to fast Apple Silicon MLX format."
    )
    parser.add_argument("model", help="Hugging Face repo ID or local path")
    parser.add_argument(
        "--bits",
        default="4",
        choices=["3", "4", "6", "8", "mixed_3_4", "mixed_4_6", "mxfp4"],
        help="Quantization bit-width or preset (default: 4)",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        help="Quantization group size (default: 64; ignored for mxfp4)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for the quantized MLX model (e.g. models/my-model-4bit)",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        print(f"Error: output directory already exists: {out_path}", file=sys.stderr)
        return 1

    convert_bin = shutil.which("mlx_lm.convert")
    if convert_bin:
        cmd = [convert_bin]
    else:
        cmd = [sys.executable, "-m", "mlx_lm.convert"]

    cmd.extend(["--hf-path", args.model, "--mlx-path", str(out_path), "-q"])

    if args.bits == "mxfp4":
        cmd.extend(["--q-mode", "mxfp4", "--q-bits", "4", "--q-group-size", "32"])
    elif args.bits in ("mixed_3_4", "mixed_4_6"):
        base_bits = "3" if args.bits == "mixed_3_4" else "4"
        cmd.extend(["--q-bits", base_bits, "--q-group-size", str(args.group_size), "--quant-predicate", args.bits])
    else:
        cmd.extend(["--q-bits", args.bits, "--q-group-size", str(args.group_size)])

    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode == 0:
        print(f"\nDone! Serve your quantized model with:\n  npm run serve -- --model {out_path}")
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
