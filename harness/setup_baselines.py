#!/usr/bin/env python3
"""Add the classical baselines (XceptionNet, F3Net) to the Effort fork, from upstream DeepfakeBench.

The Effort fork only contains the Effort detector. Upstream DeepfakeBench (SCLBD/DeepfakeBench,
CC BY-NC 4.0) has the Xception and F3Net detectors, their configs and FF++ c23 checkpoints
(release v1.0.1: xception_best.pth, f3net_best.pth). This script:

  1. shallow-clones upstream (or uses --upstream DIR),
  2. copies detectors/xception_detector.py, detectors/f3net_detector.py and the two yaml configs
     into <fork>/DeepfakeBench/training/,
  3. patches two things in the copies:
       a. the detectors load ImageNet weights from config['pretrained'] while being built. We load a
          full trained checkpoint afterwards, so that file is not needed; if it is missing we use a
          zero conv1 placeholder (F3Net needs a conv1 tensor to widen the stem);
       b. the fork's AbstractDetector declares get_test_metrics() abstract but these upstream files
          do not define it, so an empty stub is added (the harness computes metrics itself),
  4. registers both detectors in detectors/__init__.py,
  5. downloads the two checkpoints into training/weights/.

Usage:
    python3 setup_baselines.py --fork /kaggle/working/Effort [--upstream DIR] [--no-download]
Idempotent: safe to run twice.
"""
import argparse
import os
import shutil
import subprocess
import sys
import urllib.request

REL = "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/{}"
OLD = "state_dict = torch.load(config['pretrained'])"
STUB_ANCHOR = "    def build_backbone(self, config):"
STUB = ("    def get_test_metrics(self):  # stub added by harness/setup_baselines.py (metrics are computed by the harness)\n"
        "        return {}\n\n")
NEW = ("state_dict = torch.load(config['pretrained']) if os.path.exists(str(config.get('pretrained'))) "
       "else {'conv1.weight': torch.zeros(32, 3, 3, 3)}  # patched by harness/setup_baselines.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fork", required=True, help="repo root that contains DeepfakeBench/")
    ap.add_argument("--upstream", default=None, help="existing clone of SCLBD/DeepfakeBench (else cloned to /tmp)")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    train = os.path.join(args.fork, "DeepfakeBench", "training")
    if not os.path.isdir(train):
        sys.exit("not found: " + train)
    up = args.upstream
    if up is None:
        up = "/tmp/dfb_upstream"
        if not os.path.isdir(up):
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/SCLBD/DeepfakeBench.git", up], check=True)
    for name in ("xception", "f3net"):
        shutil.copy(os.path.join(up, "training", "config", "detector", f"{name}.yaml"),
                    os.path.join(train, "config", "detector", f"{name}.yaml"))
        dst = os.path.join(train, "detectors", f"{name}_detector.py")
        src = open(os.path.join(up, "training", "detectors", f"{name}_detector.py")).read()
        if OLD not in src:
            sys.exit(f"{name}_detector.py: expected line not found, upstream changed: {OLD}")
        if src.count(STUB_ANCHOR) != 1:
            sys.exit(f"{name}_detector.py: build_backbone anchor not found exactly once")
        src = src.replace(OLD, NEW).replace(STUB_ANCHOR, STUB + STUB_ANCHOR)
        open(dst, "w").write(src)
        print("installed", dst)

    init = os.path.join(train, "detectors", "__init__.py")
    text = open(init).read()
    add = ""
    if "xception_detector" not in text:
        add += "from .xception_detector import XceptionDetector\n"
    if "f3net_detector" not in text:
        add += "from .f3net_detector import F3netDetector\n"
    if add:
        open(init, "w").write(text.rstrip("\n") + "\n" + add)
        print("registered detectors in", init)

    wdir = os.path.join(train, "weights")
    os.makedirs(wdir, exist_ok=True)
    if not args.no_download:
        for fn in ("xception_best.pth", "f3net_best.pth"):
            path = os.path.join(wdir, fn)
            if os.path.exists(path) and os.path.getsize(path) > 10_000_000:
                print("have", path)
                continue
            print("downloading", fn)
            urllib.request.urlretrieve(REL.format(fn), path)
            print("  ->", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
