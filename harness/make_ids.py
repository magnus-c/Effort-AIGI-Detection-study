
import argparse
import json
import os
import random



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--splits-json", help="FF++ dataset/splits/{train,val,test}.json (list of pairs)")
    g.add_argument("--df40-json", help="a DF40 <method>_ff.json")
    ap.add_argument("--split", default="test", help="split to read from the DF40 json")
    ap.add_argument("--limit-pairs", type=int, default=None, help="keep only the first N pairs (smaller E3 train set)")
    ap.add_argument("--base-ids", default=None, help="keep only ids that are also in this ids JSON (make a subset)")
    ap.add_argument("--max-real", type=int, default=0, help="randomly keep at most N real ids (0 = all)")
    ap.add_argument("--max-fake", type=int, default=0, help="randomly keep at most N fake ids (0 = all)")
    ap.add_argument("--available-root", default=None,
                    help="folder with the FF++ mp4 files: keep only ids that exist there (a pair needs all 4 videos)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    have = None
    if args.available_root:
        have = set()
        for root, _, files in os.walk(args.available_root):
            have.update(f[:-4] for f in files if f.endswith(".mp4"))
        print(f"{len(have)} distinct names on disk under {args.available_root}")

    #extract video ids 
    ids = set()
    if args.splits_json:
        pairs = json.load(open(args.splits_json))
        if have is not None:
            n0 = len(pairs)
            pairs = [(a, b) for a, b in pairs if {a, b, f"{a}_{b}", f"{b}_{a}"} <= have]
            print(f"{len(pairs)} of {n0} split pairs have all 4 videos on disk")
        for a, b in pairs[:args.limit_pairs]:
            ids.update([a, b, f"{a}_{b}", f"{b}_{a}"])
    else:
        data = json.load(open(args.df40_json))
        (top,) = data.values()
        for label, splits in top.items():
            for info in splits.get(args.split, {}).values():
                if info["frames"]:
                    ids.add(os.path.basename(os.path.dirname(info["frames"][0])))
    
    #making sure all ids are valid and consistent        
    if have is not None and not args.splits_json:
        n0 = len(ids)
        ids &= have
        print(f"{len(ids)} of {n0} ids are on disk")
    if args.base_ids:
        ids &= set(json.load(open(args.base_ids)))
    ids = sorted(ids)
    rng = random.Random(args.seed)

    #fake id identification (give it "_")
    real = []
    fake = []
    for vid in ids:
        if "_" in vid:
            fake.append(vid)
        else:
            real.append(vid)
            
    if args.max_real and len(real) > args.max_real:
        real = sorted(rng.sample(real, args.max_real))
        
    if args.max_fake and len(fake) > args.max_fake:
        fake = sorted(rng.sample(fake, args.max_fake))

    #restore
    ids = sorted(real + fake)
    json.dump(ids, open(args.out, "w"))
    n_fake = sum("_" in i for i in ids)
    print(f"{len(ids)} ids ({len(ids) - n_fake} real, {n_fake} fake) -> {args.out}")


if __name__ == "__main__":
    main()
