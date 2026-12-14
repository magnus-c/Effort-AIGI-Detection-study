#!/usr/bin/env python3
"""E2 step 4: score a dataset JSON with the Effort checkpoint and keep EVERY frame score.

DeepfakeBench's test.py prints aggregate metrics only. This script runs the same data loader
and model but writes one CSV row per frame (dataset, image, video, label, score) so that
analyze.py can compute video-level metrics with bootstrap confidence intervals and paired
comparisons between degradation levels.

It works for any DeepfakeBench detector config (Effort, or Xception / F3Net after setup_baselines.py):
pass --detector_path, --weights_path and a --model_tag.

Run it from the DeepfakeBench folder (the CLIP path in effort_detector.py is relative to it):

    cd DeepfakeBench
    python ../harness/eval_export.py --test_dataset ffpp_L0_Deepfakes ffpp_L2_h264_Deepfakes \
        --weights_path /path/effort_clip_L14_trainOn_FaceForensic.pth \
        --rgb_dir /kaggle/working/rgb --json_dir /kaggle/working/Effort/DeepfakeBench/preprocessing/dataset_json \
        --out_dir /kaggle/working/scores --model_tag effort

Safety checks that test.py does not have:
  * every frame listed in the JSON must exist, otherwise it stops. (The stock dataset class
    silently swaps a missing frame for a random other one, which would corrupt the scores.)
  * the checkpoint may lack only the S_r/U_r/V_r buffers (rebuilt from CLIP at construction);
    any other missing or unexpected key is an error.
"""
import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_dataset", nargs="+", required=True)
    ap.add_argument("--weights_path", required=True)
    ap.add_argument("--rgb_dir", required=True)
    ap.add_argument("--json_dir", required=True)
    ap.add_argument("--out_dir", default="scores")
    ap.add_argument("--model_tag", default="effort",
                    help="model name; scores go to <out_dir>/<model_tag>/<dataset>.csv (e.g. effort, xception, f3net)")
    ap.add_argument("--detector_path", default="./training/config/detector/effort.yaml")
    ap.add_argument("--frame_num", type=int, default=None, help="frames per video at test time (config default: 8)")
    ap.add_argument("--test_videos", type=int, default=0,
                    help="use a fixed random subset of N real + N fake videos (0 = all); same subset as adapt.py")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    common.setup_paths()
    config = common.load_config(args.detector_path, args.rgb_dir, args.json_dir, args.workers, args.batch_size,
                                frame_num_test=args.frame_num)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = common.build_model(config, device)
    common.load_checkpoint(model, args.weights_path, device)

    out_dir = os.path.join(args.out_dir, args.model_tag)
    os.makedirs(out_dir, exist_ok=True)
    for name in args.test_dataset:
        ds = common.make_dataset(config, name, "test")
        common.subsample_videos(ds, args.test_videos, 12345)
        images, labels, scores = common.score_dataset(model, ds, device, args.batch_size, args.workers)
        path = os.path.join(out_dir, f"{name}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "dataset", "image", "video", "label", "score"])
            for p, l, s in zip(images, labels, scores):
                w.writerow([args.model_tag, name, p, common.parent_dir(p), l, f"{s:.6f}"])
        vauc, fauc = common.video_auc(images, labels, scores)
        print(f"wrote {path}: {len(images)} frames, {len(set(map(os.path.dirname, images)))} videos, "
              f"video AUC {vauc:.4f}, frame AUC {fauc:.4f}", flush=True)


if __name__ == "__main__":
    main()
