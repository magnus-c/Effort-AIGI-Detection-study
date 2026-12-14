#!/usr/bin/env python3
"""Computational cost of each detector: parameters and inference speed (the proposal's 'trainable
parameters, inference time per frame, frames per second').

Measures the MODEL FORWARD ONLY (random input of the model's resolution, batch of --batch frames, fp32 and
optional fp16 autocast, CUDA-synchronised, warm-up excluded). Face detection, alignment and video decoding
are not included, so the fps is an upper bound for a full live pipeline. Trainable parameters are those of
the detector as released (Effort: residual + head; Xception / F3Net: everything); the adaptation modes of
adapt.py report their own counts.

Run from DeepfakeBench/ :
    python ../harness/bench_speed.py --detectors effort xception f3net --out /kaggle/working/results/bench.csv
"""
import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

CONFIGS = {"effort": "./training/config/detector/effort.yaml",
           "xception": "./training/config/detector/xception.yaml",
           "f3net": "./training/config/detector/f3net.yaml"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detectors", nargs="+", default=["effort", "xception", "f3net"], choices=sorted(CONFIGS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default="bench.csv")
    args = ap.parse_args()

    common.setup_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in args.detectors:
        cfg = common.load_config(CONFIGS[name], "/tmp", "/tmp", 0, args.batch)
        model = common.build_model(cfg, device).eval()
        total = sum(p.numel() for p in model.parameters())
        train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        res = cfg["resolution"]
        x = torch.randn(args.batch, 3, res, res, device=device)
        for half in (False, True):
            if half and device.type != "cuda":
                continue
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                for _ in range(3):
                    model({"image": x}, inference=True)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(args.iters):
                    model({"image": x}, inference=True)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / (args.iters * args.batch)
            rows.append(dict(detector=name, device=device.type, precision="fp16" if half else "fp32",
                             resolution=res, batch=args.batch, total_params=total, trainable_params_as_released=train,
                             ms_per_frame=round(dt * 1000, 3), frames_per_second=round(1.0 / dt, 1)))
            print(rows[-1], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
