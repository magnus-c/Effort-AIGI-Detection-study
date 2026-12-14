#!/usr/bin/env python3
"""Test 1 (training from raw CLIP) and Test 3 (adaptation efficiency): train a chosen subset of parameters.

  --init clip   start from pretrained CLIP only (no Effort checkpoint): Test 1, compare adaptation methods on FF++ c23
                and score them zero-shot on other datasets (reduced scale: a small train subset, a few hundred steps)
  --init ckpt   start from the released FF++ Effort checkpoint, adapt to degraded data and track how fast the video AUC
                on held-out degraded test sets recovers (step 0 = zero-shot starting point): Test 3

Modes (what is trainable):
  residual_head   Effort: rank-1 SVD residuals U,S,V of q/k/v/out in all 24 blocks + head (196,704 + 2,050 parameters)
  head            frozen CLIP + linear head (2,050): the proposal's "CLIP baseline with a classification layer"
  lora1           frozen weights + rank-1 LoRA on the same 96 matrices + head (196,608 + 2,050): parameter-matched baseline
  all             conventional full fine-tuning: SVD layers turned back into plain linear layers, everything trained
                  (304M parameters; use --amp and a small --batch_size)

Every run appends rows to <out_dir>/curve.csv. Train and test JSONs must come from DIFFERENT videos (FF++ train vs test
ids). The released get_losses() is cross-entropy only (the orthogonality / keep-singular-value losses are not wired in),
and so is this script.

    python adapt.py --mode residual_head --init ckpt --weights_path CKPT --train_dataset ffpp_L2_h264_trn_Deepfakes \
        --test_dataset ffpp_L2_h264_Deepfakes --rgb_dir RGB --json_dir JSONS --steps 300 --n_videos 64 --out_dir runs
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


class LoRALinear(nn.Module):
    """y = x W^T + b + (x A^T) B^T with W, b frozen. B starts at 0, so the starting function is unchanged."""

    def __init__(self, weight, bias, r=1):
        super().__init__()
        out_f, in_f = weight.shape
        self.weight = nn.Parameter(weight.clone(), requires_grad=False)
        self.bias = nn.Parameter(bias.clone(), requires_grad=False) if bias is not None else None
        self.A = nn.Parameter(torch.empty(r, in_f))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_f, r))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + F.linear(F.linear(x, self.A), self.B)


def to_lora(model, r=1):
    """Replace every SVDResidualLinear by LoRALinear on the CURRENT (checkpoint-merged) weight."""
    from detectors.effort_detector import SVDResidualLinear
    targets = [(n, m) for n, m in model.backbone.named_modules() if isinstance(m, SVDResidualLinear)]
    for name, m in targets:
        parent = model.backbone
        *path, leaf = name.split(".")
        for p in path:
            parent = getattr(parent, p)
        w = m.compute_current_weight().detach()
        b = m.bias.detach() if m.bias is not None else None
        setattr(parent, leaf, LoRALinear(w, b, r).to(w.device))
    return len(targets)


def to_plain(model):
    """Replace every SVDResidualLinear by an ordinary nn.Linear holding the CURRENT merged weight, so that
    'all' is conventional full fine-tuning of CLIP rather than a re-parametrised one."""
    from detectors.effort_detector import SVDResidualLinear
    targets = [(n, m) for n, m in model.backbone.named_modules() if isinstance(m, SVDResidualLinear)]
    for name, m in targets:
        parent = model.backbone
        *path, leaf = name.split(".")
        for p in path:
            parent = getattr(parent, p)
        w = m.compute_current_weight().detach()
        lin = nn.Linear(w.shape[1], w.shape[0], bias=m.bias is not None).to(w.device)
        with torch.no_grad():
            lin.weight.copy_(w)
            if m.bias is not None:
                lin.bias.copy_(m.bias.detach())
        setattr(parent, leaf, lin)
    return len(targets)


def set_trainable(model, mode):
    for n, p in model.named_parameters():
        if mode == "all":
            p.requires_grad = True
        elif mode == "head":
            p.requires_grad = n.startswith("head")
        elif mode == "residual_head":
            p.requires_grad = n.startswith("head") or any(k in n for k in ("S_residual", "U_residual", "V_residual"))
        elif mode == "lora1":
            p.requires_grad = n.startswith("head") or n.endswith((".A", ".B"))
        else:
            raise ValueError(mode)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


subsample_videos = common.subsample_videos


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["residual_head", "head", "lora1", "all"])
    ap.add_argument("--train_dataset", nargs="+", required=True,
                    help="JSON name(s) with a train split; several names are concatenated (e.g. a mix of degradation levels)")
    ap.add_argument("--test_dataset", nargs="+", required=True, help="JSON name(s) with a test split")
    ap.add_argument("--weights_path", default=None, help="released Effort checkpoint (not needed with --init clip)")
    ap.add_argument("--init", choices=["ckpt", "clip"], default="ckpt")
    ap.add_argument("--test_videos", type=int, default=0, help="subsample test videos PER CLASS (0 = all), for speed")
    ap.add_argument("--dump_scores", default=None, help="write per-frame scores of the FINAL evaluation here (analyze.py format)")
    ap.add_argument("--model_tag", default=None, help="name used in the score CSVs (default: <init>_<mode>_s<seed>)")
    ap.add_argument("--rgb_dir", required=True)
    ap.add_argument("--json_dir", required=True)
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n_videos", type=int, default=0, help="train videos PER CLASS (0 = all)")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (less memory, slightly different numbers)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    common.setup_paths()
    config = common.load_config("./training/config/detector/effort.yaml", args.rgb_dir, args.json_dir, args.workers, 32)

    model = common.build_model(config, device)
    if args.init == "ckpt":
        if not args.weights_path:
            sys.exit("--weights_path is required with --init ckpt")
        common.load_checkpoint(model, args.weights_path, device)
    else:
        print("init: pretrained CLIP only (random linear head); no Effort checkpoint loaded")
    if args.mode == "lora1":
        print("converted", to_lora(model), "matrices to rank-1 LoRA on the merged weights")
    elif args.mode == "all":
        print("converted", to_plain(model), "SVD layers to plain linear layers for full fine-tuning")
    n_train = set_trainable(model, args.mode)
    print(f"mode {args.mode}: {n_train:,} trainable parameters")

    train_ds = common.make_dataset(config, args.train_dataset, "train")
    subsample_videos(train_ds, args.n_videos, args.seed)
    n_vid = len({p.rsplit("/", 2)[-2] for p in train_ds.data_dict["image"]})
    print(f"train: {len(train_ds)} frames from {n_vid} videos")
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                         num_workers=args.workers, collate_fn=train_ds.collate_fn)
    tests = {n: common.make_dataset(config, n, "test") for n in args.test_dataset}
    for ds in tests.values():
        subsample_videos(ds, args.test_videos, 12345)  # same test subset for every method and seed

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    tag = args.model_tag or f"{args.init}_{args.mode}_s{args.seed}"
    os.makedirs(args.out_dir, exist_ok=True)
    curve = os.path.join(args.out_dir, "curve.csv")
    new = not os.path.exists(curve)
    f = open(curve, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["mode", "init", "seed", "n_videos_per_class", "lr", "trainable", "step", "dataset",
                    "video_auc", "frame_auc", "train_loss", "seconds", "peak_mem_gb"])
    t0 = time.time()
    state = dict(loss=float("nan"))

    def evaluate(step, final=False):
        mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        for name, ds in tests.items():
            im, lb, sc = common.score_dataset(model, ds, device, 32, args.workers)
            va, fa = common.video_auc(im, lb, sc)
            w.writerow([args.mode, args.init, args.seed, args.n_videos, args.lr, n_train, step, name,
                        f"{va:.5f}", f"{fa:.5f}", f"{state['loss']:.5f}", f"{time.time() - t0:.0f}", f"{mem:.2f}"])
            f.flush()
            if final and args.dump_scores:
                d = os.path.join(args.dump_scores, tag)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{name}.csv"), "w", newline="") as g:
                    wr = csv.writer(g)
                    wr.writerow(["model", "dataset", "image", "video", "label", "score"])
                    for p, l, s_ in zip(im, lb, sc):
                        wr.writerow([tag, name, p, common.parent_dir(p), l, f"{s_:.6f}"])
            print(f"[{args.mode} seed{args.seed}] step {step:4d}  {name}: video AUC {va:.4f}  frame AUC {fa:.4f}  "
                  f"loss {state['loss']:.4f}", flush=True)

    if args.init == "ckpt":
        evaluate(0)  # zero-shot starting point of the released checkpoint (meaningless for a random head)
    model.train()
    it = iter(loader)
    ema = None
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        x = batch["image"].to(device)
        y = (batch["label"] != 0).long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
            logits = model({"image": x}, inference=False)["cls"]
            loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        cur = loss.item()
        ema = cur if ema is None else 0.9 * ema + 0.1 * cur
        state["loss"] = ema
        last = step == args.steps
        if last or (args.eval_every > 0 and step % args.eval_every == 0):
            evaluate(step, final=last)
    f.close()


if __name__ == "__main__":
    main()
