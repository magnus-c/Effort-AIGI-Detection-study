
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn import metrics

#roc auc via using Mann-Whitney U rank (idk I googled how to do it and this is what they suggest)
def fast_auc(y, s):
    y = np.asarray(y)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)

#equal error rate basically when FPR equals FNR so we have a balanced error rate for accuracy
def eer(y, s):
    if len(set(y)) < 2:
        return float("nan")
    fpr, tpr, _ = metrics.roc_curve(y, s, pos_label=1)
    fnr = 1 - tpr
    return float(fpr[np.nanargmin(np.abs(fnr - fpr))])

#average precision (the area under the precision recall curve when both fake and real)
def ap(y, s):
    if len(set(y)) == 2:
        return float(metrics.average_precision_score(y, s))
    else:
        return float("nan")


def threshold_metrics(y, s, thr=0.5):
    # Compute binary classification metrics at 0.5 (also make sure it doesnt /0 cause why wouldnt it hahahahaha)
    p = (np.asarray(s) > thr).astype(int)
    y = np.asarray(y)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())

    if len(y):
        acc = (tp + tn) / len(y)
    else:
        acc = float("nan")

    if tp + fn:
        rec = tp / (tp + fn)
    else:
        rec = float("nan")

    if tn + fp:
        spec = tn / (tn + fp)
    else:
        spec = float("nan")

    if tp + fp:
        prec = tp / (tp + fp)
    else:
        prec = float("nan")

    if np.isnan(rec) or np.isnan(spec):
        bal_acc = float("nan")
    else:
        bal_acc = (rec + spec) / 2

    if np.isnan(spec):
        fpr = float("nan")
    else:
        fpr = 1 - spec

    if np.isnan(prec) or np.isnan(rec) or (prec + rec) == 0:
        f1 = float("nan")
    else:
        f1 = (2 * prec * rec) / (prec + rec)

    return dict(
        acc=acc,
        bal_acc=bal_acc,
        precision=prec,
        recall=rec,
        fpr=fpr,
        f1=f1,
    )


def load(paths):
    rows = defaultdict(list)
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                rows[(r.get("model") or "effort", r["dataset"])].append((r["video"], int(r["label"]), float(r["score"])))
    out = {}
    for key, rr in rows.items():
        by = defaultdict(list)
        for v, l, s in rr:
            by[v].append((l, s))
        videos = {}
        for v, ls in by.items():
            labs = {l for l, _ in ls}
            if len(labs) != 1:
                sys.exit(f"{key}: video {v} has frames with different labels {labs}")
            sc = [s for _, s in ls]
            videos[v] = (labs.pop(), float(np.mean(sc)), float(np.median(sc)), len(ls))
        out[key] = dict(frame_y=np.array([l for _, l, _ in rr]), frame_s=np.array([s for _, _, s in rr]), videos=videos)
    return out

#extract aligned arrays, col 1 mean, col 2 median
def vid_arrays(videos, keys=None, col=1):
    if keys is None:
        keys = sorted(videos)
    return (np.array([videos[k][0] for k in keys]), np.array([videos[k][col] for k in keys]), keys)

#needeed for confidence intervals for video level auc fake vs real
def boot_idx(y, rng):
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    return np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])

#confidence intervals 
def ci(vals, alpha=0.05):
    v = np.asarray(vals)
    v = v[~np.isnan(v)]
    if len(v):
        lo_val = float(np.percentile(v, 100 * alpha / 2))
        hi_val = float(np.percentile(v, 100 * (1 - alpha / 2)))
        bounds = (lo_val, hi_val)
    else:
        bounds = (float("nan"), float("nan"))
    return bounds

#spliting into into tag and method for organization
def split_name(ds):
    if "_" not in ds:
        return ds, "all"
    tag, method = ds.rsplit("_", 1)
    return tag, method


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("csv", nargs="+", help="score CSVs (globs are fine)")
    ap_.add_argument("--ref", default=None, help="reference tag for paired deltas, e.g. ffpp_L0")
    ap_.add_argument("--boot", type=int, default=2000)
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--out", default="results")
    args = ap_.parse_args()

    paths = sorted({p for pat in args.csv for p in glob.glob(pat)})
    if not paths:
        sys.exit("no CSV files matched")
    data = load(paths)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    summary = []
    for (model, ds) in sorted(data):
        tag, method = split_name(ds)
        vids = data[(model, ds)]["videos"]
        y, s, _ = vid_arrays(vids)
        _, s_med, _ = vid_arrays(vids, col=2)
        auc = fast_auc(y, s)

        #bootstrap for confidence interval
        boots = []
        for _ in range(args.boot):
            ix = boot_idx(y, rng)
            boots.append(fast_auc(y[ix], s[ix]))
        lo, hi = ci(boots)

        #compare degraded vs reference on shared videos
        fy, fs = data[(model, ds)]["frame_y"], data[(model, ds)]["frame_s"]
        tm = threshold_metrics(y, s)
        row = {
            "model": model,
            "dataset": ds,
            "tag": tag,
            "method": method,
            "n_real": int((y == 0).sum()),
            "n_fake": int((y == 1).sum()),
            "n_frames": len(fy),
            "frame_auc": fast_auc(fy, fs),
            "frame_ap": ap(fy, fs),
            "video_auc": auc,
            "video_auc_lo": lo,
            "video_auc_hi": hi,
            "video_auc_median_agg": fast_auc(y, s_med),
            "video_eer": eer(y, s),
            "video_ap": ap(y, s),
            "acc_at_0p5": tm["acc"],
            "bal_acc_at_0p5": tm["bal_acc"],
            "precision_at_0p5": tm["precision"],
            "recall_tpr_at_0p5": tm["recall"],
            "fpr_at_0p5": tm["fpr"],
            "f1_at_0p5": tm["f1"],
            "ref": "",
            "delta_auc": "",
            "delta_lo": "",
            "delta_hi": "",
            "n_pair": "",
            "retained_pct": ""
        }
        if args.ref:
            refkey = (model, f"{args.ref}_{method}")
        else:
            refkey = None
            
        if refkey and tag != args.ref and refkey in data:
            vr = data[refkey]["videos"]
            common = sorted(set(vr) & set(vids))
            yr, sr, _ = vid_arrays(vr, common)
            yd, sd, _ = vid_arrays(vids, common)
            if len(set(yr)) == 2:
                d0 = fast_auc(yd, sd) - fast_auc(yr, sr)
                ds_ = []
                for _ in range(args.boot):
                    ix = boot_idx(yr, rng)
                    ds_.append(fast_auc(yd[ix], sd[ix]) - fast_auc(yr[ix], sr[ix]))
                dlo, dhi = ci(ds_)
                ref_auc = fast_auc(*vid_arrays(vr)[:2])
                if ref_auc:
                    retained = 100.0 * auc / ref_auc
                else:
                    retained = ""

                row.update(ref=args.ref, delta_auc=d0, delta_lo=dlo, delta_hi=dhi, n_pair=len(common), retained_pct=retained)
        summary.append(row)
    
    # write full metrics table
    keys = list(summary[0].keys())
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)

    #model-by-dataset video AUC matrix for quick cross-model comparison, google said to do this
    models = sorted({r["model"] for r in summary})
    dsets = sorted({r["dataset"] for r in summary})
    piv = {(r["model"], r["dataset"]): r["video_auc"] for r in summary}
    with open(os.path.join(args.out, "auc_by_model_dataset.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + dsets)
        for mo in models:
            out_row = [mo]
            for d in dsets:
                if (mo, d) in piv:
                    out_row.append(f"{piv[(mo, d)]:.4f}")
                else:
                    out_row.append("")
            w.writerow(out_row)
    print(f"{len(summary)} model/dataset rows -> {args.out}/summary.csv and auc_by_model_dataset.csv")


if __name__ == "__main__":
    main()
