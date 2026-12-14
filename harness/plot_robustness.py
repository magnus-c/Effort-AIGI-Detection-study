#plot results of summary csv from analyze
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PANELS = [
    ("Combined WebRTC-like", ["L0", "L1", "L2", "L3"]),
    ("Compression only (CRF)", ["L0", "C28", "C36", "C44"]),
    ("Downscale only (max height)", ["L0", "D480", "D360", "D240"]),
    ("Frame rate only (max fps)", ["L0", "F15", "F10", "F5"]),
    ("Blur only (sigma)", ["L0", "B1", "B2", "B3"]),
]
XLAB = {"L0": "clean", "L1": "L1", "L2": "L2", "L3": "L3", "C28": "28", "C36": "36", "C44": "44",
        "D480": "480", "D360": "360", "D240": "240", "F15": "15", "F10": "10", "F5": "5",
        "B1": "1", "B2": "2", "B3": "3"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--codec", default="h264")
    ap.add_argument("--methods", nargs="*", default=None, help="restrict to these methods (default: all present)")
    ap.add_argument("--models", nargs="*", default=None, help="restrict to these models (default: all present)")
    args = ap.parse_args()

   
    d = pd.read_csv(args.summary)
    if args.methods:
        d = d[d.method.isin(args.methods)]
    if args.models:
        d = d[d.model.isin(args.models)]

    #hopefully this plots everything idk pls help
    models = sorted(d.model.unique())
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4.0 * len(PANELS), 3.5), sharey=True)
    for ax, (title, levels) in zip(axes, PANELS):
        for mo in models:
            xs, ys, lo, hi = [], [], [], []
            for i, lv in enumerate(levels):
                tag = "ffpp_L0" if lv == "L0" else f"ffpp_{lv}_{args.codec}"
                r = d[(d.model == mo) & (d.tag == tag)]
                if r.empty:
                    continue
                xs.append(i)
                ys.append(r.video_auc.mean())
                lo.append(r.video_auc.mean() - r.video_auc_lo.mean())
                hi.append(r.video_auc_hi.mean() - r.video_auc.mean())
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=mo)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([XLAB[l] for l in levels])
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("video AUC")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
