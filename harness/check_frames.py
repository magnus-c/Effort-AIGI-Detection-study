import argparse
import json
import os
import sys

METHODS = ["blendface", "e4s", "facedancer", "fsgan", "inswap", "mobileswap", "simswap", "uniface"]

#just making sure that every test-split frame file in each method json exists under rgb 
def main():
    #argument setup for writefile
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-dir", required=True)
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    args = ap.parse_args()
    
    total_missing = 0
    for m in args.methods:
        top = json.load(open(os.path.join(args.json_dir, f"{m}_ff.json")))[f"{m}_ff"]
        total = missing = 0
        for split in top.values():
            for video in split["test"].values():
                for f in video["frames"]:
                    total += 1
                    missing += not os.path.exists(os.path.join(args.rgb, f))
        total_missing += missing
        print(f"{m:11s} frames {total:7d}  missing {missing}")
    if total_missing:
        sys.exit("frames are missing: do not trust a test run until this is 0")
    print("pre-flight OK")


if __name__ == "__main__":
    main()
