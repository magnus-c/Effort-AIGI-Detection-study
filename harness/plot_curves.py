
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

#basically plotting for E3 curves from curve.csv
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="curves.png")
    args = ap.parse_args()
    
    df = pd.read_csv(args.csv)
    panels = sorted(df.groupby(["dataset", "n_videos_per_class"]).groups)
    ncols = min(4, len(panels))
    nrows = -(-len(panels) // ncols)
    
    #pls help idk im too tired
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (ds, nv) in zip(axes.flat, panels):
        sub = df[(df.dataset == ds) & (df.n_videos_per_class == nv)]
        for mode, g in sub.groupby("mode"):
            agg = g.groupby("step").video_auc.agg(["mean", "min", "max"])
            n_par = int(g.trainable.iloc[0])
            ax.plot(agg.index, agg["mean"], marker="o", ms=3, label=f"{mode} ({n_par:,} params)")
            ax.fill_between(agg.index, agg["min"], agg["max"], alpha=0.2)
        
        if nv == 0:
            vid_label = "all"
        else:
            vid_label = str(nv)
        ax.set_title(f"{ds}\n{vid_label} train videos/class", fontsize=9)
        ax.set_xlabel("optimisation step")
        ax.set_ylabel("video AUC")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
