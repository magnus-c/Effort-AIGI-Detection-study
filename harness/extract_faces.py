
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from imutils import face_utils
from skimage import transform as trans


cv2.setNumThreads(1)
_DET = None

def detector():
    global _DET
    if _DET is None:
        import dlib
        _DET = dlib.get_frontal_face_detector()
    return _DET

_PRED = None

def predictor(path):
    global _PRED
    if _PRED is None:
        import dlib
        _PRED = dlib.shape_predictor(path)
    return _PRED

#alot of this code is gonna from  demo.py from the forked https://github.com/sever46/Effort-AIGI-Detection repo

#taken directly from repo
def get_keypts(image, face, predictor, face_detector):
    # detect the facial landmarks for the selected face
    shape = predictor(image, face)
    
    # select the key points for the eyes, nose, and mouth
    leye = np.array([shape.part(37).x, shape.part(37).y]).reshape(-1, 2)
    reye = np.array([shape.part(44).x, shape.part(44).y]).reshape(-1, 2)
    nose = np.array([shape.part(30).x, shape.part(30).y]).reshape(-1, 2)
    lmouth = np.array([shape.part(49).x, shape.part(49).y]).reshape(-1, 2)
    rmouth = np.array([shape.part(55).x, shape.part(55).y]).reshape(-1, 2)
    
    pts = np.concatenate([leye, reye, nose, lmouth, rmouth], axis=0)

    return pts

#taken directly from repo
def extract_aligned_face_dlib(face_detector, predictor, image, res=224, mask=None):
    def img_align_crop(img, landmark=None, outsize=None, scale=1.3, mask=None):
        """ 
        align and crop the face according to the given bbox and landmarks
        landmark: 5 key points
        """

        M = None
        target_size = [112, 112]
        dst = np.array([
            [30.2946, 51.6963],
            [65.5318, 51.5014],
            [48.0252, 71.7366],
            [33.5493, 92.3655],
            [62.7299, 92.2041]], dtype=np.float32)

        if target_size[1] == 112:
            dst[:, 0] += 8.0

        dst[:, 0] = dst[:, 0] * outsize[0] / target_size[0]
        dst[:, 1] = dst[:, 1] * outsize[1] / target_size[1]

        target_size = outsize

        margin_rate = scale - 1
        x_margin = target_size[0] * margin_rate / 2.
        y_margin = target_size[1] * margin_rate / 2.

        # move
        dst[:, 0] += x_margin
        dst[:, 1] += y_margin

        # resize
        dst[:, 0] *= target_size[0] / (target_size[0] + 2 * x_margin)
        dst[:, 1] *= target_size[1] / (target_size[1] + 2 * y_margin)

        src = landmark.astype(np.float32)

        # use skimage tranformation
        tform = trans.SimilarityTransform()
        tform.estimate(src, dst)
        M = tform.params[0:2, :]

        # M: use opencv
        # M = cv2.getAffineTransform(src[[0,1,2],:],dst[[0,1,2],:])

        img = cv2.warpAffine(img, M, (target_size[1], target_size[0]))

        if outsize is not None:
            img = cv2.resize(img, (outsize[1], outsize[0]))
        
        if mask is not None:
            mask = cv2.warpAffine(mask, M, (target_size[1], target_size[0]))
            mask = cv2.resize(mask, (outsize[1], outsize[0]))
            return img, mask
        else:
            return img

    # Image size
    height, width = image.shape[:2]

    # Convert to rgb
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Detect with dlib
    faces = face_detector(rgb, 1)
    if len(faces):
        # For now only take the biggest face
        face = max(faces, key=lambda rect: rect.width() * rect.height())
        
        # Get the landmarks/parts for the face in box d only with the five key points
        landmarks = get_keypts(rgb, face, predictor, face_detector)

        # Align and crop the face
        cropped_face = img_align_crop(rgb, landmarks, outsize=(res, res), mask=mask)
        cropped_face = cv2.cvtColor(cropped_face, cv2.COLOR_RGB2BGR)
        
        # Extract the all landmarks from the aligned face
        face_align = face_detector(cropped_face, 1)
        landmark = predictor(cropped_face, face_align[0])
        landmark = face_utils.shape_to_np(landmark)

        return cropped_face, landmark,face
    
    else:
        return None, None
        
def classify(path):
    #return the group of a video file from its path
    parts = path.replace("\\", "/").split("/")
    if "Celeb-synthesis" in parts:  
        return "Celeb-synthesis"
    if "Celeb-real" in parts or "YouTube-real" in parts:
        return "real"
    if "original_sequences" in parts:
        return "real"
    if "manipulated_sequences" in parts:
        i = len(parts) - 1 - parts[::-1].index("manipulated_sequences")
        if i + 1 < len(parts):
            return parts[i + 1]
        else:
            return None
    return None

def process(job):
    path, group, vid, out_dir, num_frames, resume, lm_path = job
    row = dict(group=group, video=vid, n_video_frames=0, n_sampled=0, n_faces=0, status="ok")
    
    if resume and os.path.isdir(out_dir):
        for f in os.listdir(out_dir):
            if f.endswith(".png"):
                row["status"] = "cached"  
                return row
    #check framecount and pick evenly spaced frames to sample
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        row["status"] = "cannot_open"
        return row
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        row["status"] = "no_frame_count"
        return row
    row["n_video_frames"] = n
    want = set(np.unique(np.linspace(0, n - 1, num_frames).round().astype(int)).tolist())
    row["n_sampled"] = len(want)
    os.makedirs(out_dir, exist_ok=True)
    det = detector()
    
    #basically grab every frame but only decode the want ones
    i = 0
    while i <= max(want):
        if not cap.grab():
            break
        if i in want:
            ok, bgr = cap.retrieve()
            if ok:
                try:
                    out = extract_aligned_face_dlib(det, predictor(lm_path), bgr)   # (crop, landmarks, face) or (None, None)
                    if out[0] is not None:
                        cv2.imwrite(os.path.join(out_dir, f"{i:03d}.png"), out[0])
                        row["n_faces"] += 1
                except IndexError:  
                    out = (None, None)
                
        i += 1
    cap.release()
    if row["n_faces"] == 0:
        row["status"] = "no_face"
    return row

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-root", required=True, help="e.g. DEG/L2_h264 or the clean c23 folder")
    ap.add_argument("--rgb-root", required=True, help="the rgb_dir used by the config; frames go below it")
    ap.add_argument("--tag", required=True, help="sub-folder name, e.g. ffpp_L2_h264")
    ap.add_argument("--ids", default=None, help="JSON list of video stems to keep (default: all)")
    ap.add_argument("--methods", nargs="+", default=["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"])
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--landmarks", default=os.environ.get("LANDMARKS", "shape_predictor_81_face_landmarks.dat"), help="dlib 81-point predictor (DeepfakeBench/preprocessing/shape_predictor_81_face_landmarks.dat)")
    ap.add_argument("--upsample", type=int, default=1, help="dlib upsampling; 0 is ~4x faster, may miss small faces")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="skip videos that already have frames")
    args = ap.parse_args()

    if not os.path.isfile(args.landmarks):
        sys.exit("landmark model not found: " + args.landmarks + "  (use --landmarks)")
    if args.ids:
        with open(args.ids) as f:
            ids = set(json.load(f))
    else:
        ids = None
    jobs = []
    for root, _, files in os.walk(args.video_root):
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() != ".mp4" or (ids is not None and stem not in ids):
                continue
            p = os.path.join(root, f)
            g = classify(p)
            if g is None or (g != "real" and g not in args.methods):
                continue
            out_dir = os.path.join(args.rgb_root, args.tag, g, "frames", stem)
            jobs.append((p, g, stem, out_dir, args.num_frames, args.resume, args.landmarks))
    if not jobs:
        sys.exit("no matching videos under " + args.video_root)
    print(f"{len(jobs)} videos -> {os.path.join(args.rgb_root, args.tag)}")

    #run face extraction and log progress every 50 videos
    with Pool(args.workers) as pool:
        rows = []
        for k, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2), 1):
            rows.append(r)
            if k % 50 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}", flush=True)
                
    #restore 
    log = os.path.join(args.rgb_root, args.tag, "extract_log.csv")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    old = {}
    if os.path.exists(log):
        with open(log) as fh:
            old = {(r["group"], r["video"]): r for r in csv.DictReader(fh)}
    for r in rows:
        if r["status"] == "cached":
            prev = old.get((r["group"], r["video"]))
            if prev:
                r.update({k: int(prev[k]) for k in ("n_video_frames", "n_sampled", "n_faces")})
                r["status"] = prev["status"]
            else:  
                d = os.path.join(args.rgb_root, args.tag, r["group"], "frames", r["video"])
                png_count = 0
                for f in os.listdir(d):
                    if f.endswith(".png"):
                        png_count += 1
                r["n_faces"] = r["n_sampled"] = png_count
                            
    with open(log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "video", "n_video_frames", "n_sampled", "n_faces", "status"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["group"], r["video"])))
        
    print("face detection summary (frames with a face / frames sampled):")
    for g in sorted(set(r["group"] for r in rows)):
        rr = []
        for r in rows:
            if r["group"] == g:
                rr.append(r)
        s, f = sum(r["n_sampled"] for r in rr), sum(r["n_faces"] for r in rr)
        dead = sum(r["status"] in ("no_face", "cannot_open", "no_frame_count") for r in rr)
        print(f"  {g:15s} videos {len(rr):4d}  frames {f}/{s} ({100.0 * f / max(s, 1):.1f}%)  unusable videos {dead}")


if __name__ == "__main__":
    main()
