
import argparse
import json
import os
import sys

LABELS = {  # label strings already present in test_config.yaml's label_dict
    "real": "FF-real", "Deepfakes": "FF-DF", "Face2Face": "FF-F2F",
    "FaceSwap": "FF-FS", "NeuralTextures": "FF-NT",
}

#sort frames numerically first
def frame_key(name):
    stem = os.path.splitext(name)[0]
    if stem.isdigit():
        return (0, int(stem))
    else:
        return (1, stem)

#scans for existing frames and sort
def scan(group_dir):
    out = {}
    names = []
    fr = os.path.join(group_dir, "frames")
    if not os.path.isdir(fr):
        return out
        
    for vid in sorted(os.listdir(fr)):
        for f in os.listdir(os.path.join(fr, vid)):
            if f.endswith(".png"):
                names.append(f)
        names = sorted(names, key=frame_key)
        if names:
            out[vid] = names
    return out


def main():
    #im stupid and forgot this and kept getting attrbute errors, basically just what flags exist/need to be decalred to run
    #stupid ass writefile bullshit I keep forgetting
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb-root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--json-dir", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--min-frames", type=int, default=1, help="drop videos with fewer face crops than this")
    args = ap.parse_args()

    base = os.path.join(args.rgb_root, args.tag)
    
    groups = []
    for g in sorted(os.listdir(base)):
        if os.path.isdir(os.path.join(base, g)):
            groups.append(g)
            
    if "real" not in groups:
        sys.exit(f"no 'real' folder under {base}")
    os.makedirs(args.json_dir, exist_ok=True)

    #build per video entries 
    def entries(g):
        lab = LABELS[g]
        d = {}
        for vid, names in scan(os.path.join(base, g)).items():
            if len(names) >= args.min_frames:
                d[vid] = {"label": lab, "frames": [f"{args.tag}/{g}/frames/{vid}/{n}" for n in names]}
        return d
    #make a json for each fake method with labels (real/fake)
    real = entries("real")
    for g in groups:
        if g == "real" or g not in LABELS:
            continue
        fake = entries(g)
        name = f"{args.tag}_{g}"
        doc = {name: {LABELS["real"]: {args.split: real}, LABELS[g]: {args.split: fake}}}
        path = os.path.join(args.json_dir, name + ".json")
        with open(path, "w") as f:
            json.dump(doc, f)
        nr = sum(len(v["frames"]) for v in real.values())
        nf = sum(len(v["frames"]) for v in fake.values())
        print(f"{path}: real {len(real)} videos / {nr} frames, {g} {len(fake)} videos / {nf} frames")


if __name__ == "__main__":
    main()
