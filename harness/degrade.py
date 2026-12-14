
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REF_CRF = 18

# higher = more degrade: combined stream tiers (L), CRF sweeps (C), Gaussian blur (B)
# lower = more degrade: downscaling (D), frame rate drop (F)
LEVELS = {
    "L1": dict(max_h=720, fps=30, kbps=1500), "L2": dict(max_h=480, fps=20, kbps=600),
    "L3": dict(max_h=360, fps=15, kbps=250, blur=1.0),
    "C28": dict(crf=28), "C36": dict(crf=36), "C44": dict(crf=44),
    "D480": dict(max_h=480, crf=REF_CRF), "D360": dict(max_h=360, crf=REF_CRF), "D240": dict(max_h=240, crf=REF_CRF),
    "F15": dict(fps=15, crf=REF_CRF), "F10": dict(fps=10, crf=REF_CRF), "F5": dict(fps=5, crf=REF_CRF),
    "B1": dict(blur=1.0, crf=REF_CRF), "B2": dict(blur=2.0, crf=REF_CRF), "B3": dict(blur=3.0, crf=REF_CRF),
}


def probe(path):
    #gets the width, height, fps, kbps of the first video stream
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate,duration:format=duration,size", "-of", "json", path]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    s = out["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    
    #fallback if stuff is missing
    if s.get("duration"):
        dur = float(s["duration"])
    elif out["format"].get("duration"):
        dur = float(out["format"]["duration"])
    else:
        dur = 0.0
        
    if out["format"].get("size"):
        size = float(out["format"]["size"])
    else:
        size = float(os.path.getsize(path))
        
    if dur > 0:
        kbps = (size * 8) / dur / 1000.0
    else:
        kbps = 0.0
    return int(s["width"]), int(s["height"]), float(num) / float(den), kbps

#outputs a degraded video from the source video, basically this is what get called
def build_cmd(src, dst, level, src_fps):
    cfg = LEVELS[level]
    vf, fps = [], None

    #clamp fps so no dupes
    if cfg.get("fps"):
        fps = min(cfg["fps"], round(src_fps))
        vf.append(f"fps={fps}")

    # scale to new height and preserve aspect ratio, hopefully stack overflow is correct on how to do this   
    if cfg.get("max_h"):
        vf.append(f"scale=-2:min(ih\\,{cfg['max_h']})")
    else:
        vf.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")
        
    #add blur     
    if cfg.get("blur"):
        vf.append(f"gblur=sigma={cfg['blur']}")
        
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-vf", ",".join(vf), "-c:v", "libx264", "-preset", "veryfast"]
    
    # to mimic WebRTC conditions we use low delay, rate controlled, a keyframe every ~4 s for video stream
    if cfg.get("kbps"):  
        k = cfg["kbps"]
        cmd += ["-profile:v", "baseline", "-tune", "zerolatency", "-b:v", f"{k}k", "-maxrate", f"{k}k","-bufsize", f"{max(k // 2, 1)}k", "-g", str(4 * (fps or round(src_fps) or 30))]
    else:
        cmd += ["-crf", str(cfg["crf"])]
    return cmd + ["-pix_fmt", "yuv420p", dst]


def find_videos(in_root, ids, methods):
    #blame my shitty computer and messy data
    vids = []
    for root, _, files in os.walk(in_root):
        parts = root.split(os.sep)

        #filters by degradation method for the fakes
        if methods and "manipulated_sequences" in parts:
            i = len(parts) - 1 - parts[::-1].index("manipulated_sequences")
            if i + 1 < len(parts) and parts[i + 1] not in methods:
                continue
                
        for f in files:
            if not f.lower().endswith(".mp4"):
                continue
            if ids is not None and f[:-4] not in ids:
                continue
            vids.append(os.path.join(root, f))
            
    return sorted(vids)


def work(job):
    src, dst, level = job
    row = dict(src=src, out=dst, level=level, status="ok")
    try:
        w0, h0, fps0, kbps0 = probe(src)
        row.update(src_w=w0, src_h=h0, src_fps=round(fps0, 2), src_kbps=round(kbps0, 1))
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            subprocess.run(build_cmd(src, dst, level, fps0), check=True, capture_output=True, text=True)
        w, h, fps, kbps = probe(dst)
        row.update(w=w, h=h, fps=round(fps, 2), target_kbps=LEVELS[level].get("kbps", ""),
                   crf=LEVELS[level].get("crf", ""), achieved_kbps=round(kbps, 1))
    except subprocess.CalledProcessError as e:
        row["status"] = "ffmpeg_error: " + (e.stderr or "")[-200:]
    except Exception as e:  # keep going, report at the end
        row["status"] = f"error: {e}"
    return row


def main():
    #atp u should know, im going to stop writing this comment from now on, arguments for running the file
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-root", required=True, help="folder with the FF++ c23 mp4 files (any depth)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"], choices=sorted(LEVELS))
    ap.add_argument("--ids", default=None, help="JSON list of video stems to keep (default: all)")
    ap.add_argument("--methods", nargs="*", default=None, help="only fakes of these manipulation methods; reals always kept")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    if args.ids:
        with open(args.ids, "r", encoding="utf-8") as handle:
            ids = set(json.load(handle))
    else:
        ids = None
    if args.methods:
        method_filter = set(args.methods)
    else:
        method_filter = None
    vids = find_videos(args.in_root, ids, method_filter)
    
    if not vids:
        sys.exit("no .mp4 files found under " + args.in_root)
    print(f"{len(vids)} videos, levels {args.levels}")
    keys = ["src", "out", "level", "status", "src_w", "src_h", "src_fps", "src_kbps", "w", "h", "fps", "target_kbps", "crf", "achieved_kbps"]

    #call funtion to degrade, confirm then print logs 
    for level in args.levels:
        out_dir = os.path.join(args.out_root, f"{level}_h264")
        jobs = [(v, os.path.join(out_dir, os.path.relpath(v, args.in_root)), level) for v in vids]
        with ThreadPoolExecutor(args.workers) as ex:
            rows = list(ex.map(work, jobs))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        ok = [r for r in rows if r["status"] == "ok"]
        if LEVELS[level].get("kbps"):
            target = LEVELS[level]["kbps"]
        else:
            target = f"CRF {LEVELS[level]['crf']}"
        print(f"{level}: {len(ok)} ok, {len(rows) - len(ok)} failed, mean achieved "
              f"{sum(r['achieved_kbps'] for r in ok) / max(len(ok), 1):.0f} kbps (target {target})")
        for r in [r for r in rows if r["status"] != "ok"][:5]:
            print("  FAILED", r["src"], r["status"])


if __name__ == "__main__":
    main()
