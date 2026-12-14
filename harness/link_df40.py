import argparse
import json
import os
import random
import shutil
import sys

METHODS = ["blendface", "e4s", "facedancer", "fsgan", "inswap", "mobileswap", "simswap", "uniface"]
TOP = "deepfakes_detection_datasets"

#basically to save runtime so it doesnt take years
def walk_depth(root, max_depth):
    root = root.rstrip("/")
    base = root.count("/")
    for cur, dirs, _ in os.walk(root):
        if cur.count("/") - base >= max_depth:
            dirs[:] = []
        yield cur, dirs


def frac(base, tails):
    return sum(os.path.exists(os.path.join(base, t)) for t in tails) / max(1, len(tails))

#pick first frames from up to n/2 videos, then fill with random frames and deduplicate
def pick_sample(videos, n, rng):
    firsts = [v[0] for v in videos if v]
    rng.shuffle(firsts)
    allf = [f for v in videos for f in v]
    s = firsts[: n // 2] + rng.sample(allf, min(n - min(len(firsts), n // 2), len(allf)))
    return list(dict.fromkeys(s))

#make sure that the path for getting data is clean
def relink(path, target):
    if os.path.islink(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.symlink(target, path)

#basically just setup to make sure that the folder actually holds the methods frame files and the paths are correct
def resolve_fake(ds, m, tails, vids):
    best = (None, 0.0)
    candidate = []
    root = os.path.join(ds, m)
    if os.path.isdir(root):
        for cur, dirs in walk_depth(root, 5):
            if "frames" in dirs:
                candidate.append(cur)
                
    #score each candidate folder by how many sampled frames           
    for c in candidate:
        sc = frac(c, tails)
        if sc > best[1]:
            best = (c, sc)
            
    #early stopping 95% of sampled frames is enough to run accurately
    if best[1] >= 0.95:
        return best
        
    # fallback if we cant find it just look for video folder and use its parent, I basically found this code on stack overflow and repurposed it
    v = vids[0]
    root = os.path.join(ds, m)
    if os.path.isdir(root):
        for cur, dirs in walk_depth(root, 16):
            if v in dirs:
                parent = cur  # .../<parent>/<video>
                tails2 = [t.split("frames/", 1)[1] for t in tails]
                sc = frac(parent, tails2)
                if sc > best[1]:
                    best = (("NESTED", parent), sc)
                break
    return best


def main():
    #stupid writefile arguments again fixing please work 
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", required=True, help="dataset roots in order of preference")
    ap.add_argument("--rgb", required=True, help="rgb_dir used by the harness")
    ap.add_argument("--json-dir", required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    
    rng = random.Random(args.seed)
    os.makedirs(args.json_dir, exist_ok=True)
    #filter attached directories 
    datasets = [d.rstrip("/") for d in args.datasets if os.path.isdir(d)]
    for d in args.datasets:
        if d.rstrip("/") not in datasets:
            print(f"note: {d} is not attached, skipped")

    real_tails_all = {}  
    chosen = {}
    problems = 0
    print(f"{'method':11s} {'dataset':22s} {'test real/fake videos':>22s} {'fake frames found':>18s}  note")
    
    for m in args.methods:
        done = False
        report = []
        #try datasets if they have ff.json and >=95% samples 
        for ds in datasets:
            jp = os.path.join(ds, f"{m}_ff.json")
            if not os.path.exists(jp):
                report.append(f"{os.path.basename(ds)}: no {m}_ff.json")
                continue
            top = list(json.load(open(jp)).values())[0]
            fake_vids, real_vids = [], []
            
            #collecting test split frame lists seperated into real vs fake
            for label, splits in top.items():
                vs = [v["frames"] for v in splits.get("test", {}).values() if v["frames"]]
                (real_vids if "real" in label.lower() else fake_vids).extend(vs)
            real_tails_all.setdefault(ds, []).extend(pick_sample(real_vids, args.sample // 2, rng))
            if not fake_vids:
                report.append(f"{os.path.basename(ds)}: JSON has no test fakes")
                continue
            marker = f"{TOP}/DF40/{m}/ff/"
            sample = pick_sample(fake_vids, args.sample, rng)
            
            #getting frame paths, found code on stackoverflow and repurposed it for this project
            tails = [f.split(marker, 1)[1] for f in sample if marker in f]
            if not tails:
                report.append(f"{os.path.basename(ds)}: unexpected path format e.g. {sample[0]}")
                continue
            vids = [t.split("/")[1] for t in tails]
            where, sc = resolve_fake(ds, m, tails, vids)
            n_real, n_fake = len(real_vids), len(fake_vids)
            if where is not None and sc >= 0.95:
                dst = os.path.join(args.rgb, TOP, "DF40", m, "ff")
                if isinstance(where, tuple):  
                    if os.path.islink(dst):
                        os.unlink(dst)
                    elif os.path.isdir(dst):
                        shutil.rmtree(dst)
                    os.makedirs(dst)
                    os.symlink(where[1], os.path.join(dst, "frames"))
                    note = f"linked ff/frames -> {where[1]}"
                else:
                    relink(dst, where)
                    note = f"linked ff -> {where}"
                    
                #for downsteam eval
                shutil.copy(jp, os.path.join(args.json_dir, f"{m}_ff.json"))
                print(f"{m:11s} {os.path.basename(ds):22s} {n_real:>10d}/{n_fake:<11d} {sc:>17.0%}  {note}")
                chosen[m] = ds
                done = True
                break
            report.append(f"{os.path.basename(ds)}: only {sc:.0%} of sampled frames found")
        if not done:
            problems += 1
            print(f"{m:11s} NOT RESOLVED  ({'; '.join(report)})")

    #FF++ real frames
    sample_real = []
    for ds in chosen.values():
        sample_real.extend(real_tails_all.get(ds, []))
    sample_real = list(dict.fromkeys(sample_real))
    marker = f"{TOP}/FaceForensics++/"
    #verification cap at 200 sampled paths for fast startup
    rtails = [f.split(marker, 1)[1] for f in sample_real if marker in f]
    rtails = rng.sample(rtails, min(len(rtails), 200))
    best = (None, 0.0)

    #rn my datasets are really messy so we need this 
    for ds in datasets:
        for cur, dirs in walk_depth(ds, 5):
            if "original_sequences" in dirs and os.path.isdir(os.path.join(cur, "original_sequences", "youtube", "c23", "frames")):
                sc = frac(cur, rtails)
                if sc > best[1]:
                    best = (cur, sc)
    if best[0] is not None and best[1] >= 0.98:
        relink(os.path.join(args.rgb, TOP, "FaceForensics++"), best[0])
        print(f"\nFF++ real frames: {best[1]:.0%} of {len(rtails)} sampled found; linked FaceForensics++ -> {best[0]}")
    else:
        problems += 1
        print(f"\nFF++ real frames NOT RESOLVED (best {best[1]:.0%} at {best[0]}); "
              f"the JSON wants {TOP}/FaceForensics++/original_sequences/youtube/c23/frames/<id>/<n>.png")
    if problems:
        print(f"\n{problems} problem(s) above. Send me this output.")
        sys.exit(1)
    print("\nAll methods resolved. The E1 pre-flight cell checks every frame next.")


if __name__ == "__main__":
    main()
