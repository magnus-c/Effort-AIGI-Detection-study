#helpers, most of the functions are based on test.py code from the base repo
import os
import sys

import numpy as np
import torch
import yaml


def setup_paths():
    sys.path.insert(0, os.path.join(os.getcwd(), "training"))

#build a single dict for deepfakebench model
def load_config(detector_path, rgb_dir, json_dir, workers=4, batch_size=32, frame_num_test=None, frame_num_train=None, aug=False):
    with open(detector_path) as f:
        config = yaml.safe_load(f)
    with open("./training/config/test_config.yaml") as f:  # label_dict etc.
        config.update(yaml.safe_load(f))
    config["rgb_dir"] = rgb_dir
    config["dataset_json_folder"] = json_dir
    config["workers"] = workers
    config["test_batchSize"] = batch_size
    config["lmdb"] = False
    config["use_data_augmentation"] = aug
    fn = dict(config["frame_num"])
    if frame_num_test:
        fn["test"] = frame_num_test
    if frame_num_train:
        fn["train"] = frame_num_train
    config["frame_num"] = fn
    return config


def build_model(config, device):
    from detectors import DETECTOR
    return DETECTOR[config["model_name"]](config).to(device)

#load a released/adapted checkpoint. S_r/U_r/V_r buffers can be rebuilt from the original CLIP weights by the SVD at construction 
def load_checkpoint(model, path, device):
    ckpt = torch.load(path, map_location=device)
    if "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    weights = {k.replace("module.", ""): v for k, v in ckpt.items()}
    res = model.load_state_dict(weights, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.endswith(("S_r", "U_r", "V_r"))]
    print(f"checkpoint loaded: {len(res.missing_keys)} S_r/U_r/V_r buffers rebuilt from CLIP, nothing else missing")

#basically just use deepfakeabstractbasedataset and setup a dataset based on what we're doing
def make_dataset(config, name, mode):
    from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
    cfg = dict(config)
    if mode == "test":
        cfg["test_dataset"] = name
    else:
        if isinstance(name, str):
            cfg["train_dataset"] = [name]
        else:
            cfg["train_dataset"] = list(name)
    ds = DeepfakeAbstractBaseDataset(config=cfg, mode=mode)
    missing = [p for p in ds.data_dict["image"] if not os.path.exists(os.path.join(config["rgb_dir"], p))]
    return ds


def subsample_videos(ds, n_per_class, seed):
    #keep n_per_class random videos of each class to give every model the same test subset.
    import random
    if not n_per_class:
        return
    rng = random.Random(seed)
    
    #group frames by label and video id
    by = {}
    for i, (p, l) in enumerate(zip(ds.data_dict["image"], ds.data_dict["label"])):
        by.setdefault((int(l != 0), p.rsplit("/", 2)[-2]), []).append(i)

    #sort keys, then shuffle then pick up to n_per_class videos for real/fake
    keep = []
    for cls in (0, 1):
        vids = sorted(k for k in by if k[0] == cls)
        rng.shuffle(vids)
        for k in vids[:n_per_class]:
            keep += by[k]

    #restore
    keep.sort()
    ds.image_list = [ds.data_dict["image"][i] for i in keep]
    ds.label_list = [ds.data_dict["label"][i] for i in keep]
    ds.data_dict = {"image": ds.image_list, "label": ds.label_list}


def parent_dir(p):
    return os.path.basename(os.path.dirname(p))


@torch.no_grad()
def score_dataset(model, ds, device, batch_size=32, workers=4):
    # basically run inference, then restore back to training to keep model state consistent, returns image paths, labels, predicted probabilies
    was_training = model.training
    model.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=ds.collate_fn, drop_last=False)
    scores = []
    for batch in loader:
        out = model({"image": batch["image"].to(device)}, inference=True)
        scores.extend(out["prob"].float().cpu().tolist())

    #restore
    model.train(was_training)
    images = list(ds.data_dict["image"])
    labels = [int(l != 0) for l in ds.data_dict["label"]]
    assert len(scores) == len(images), (len(scores), len(images))
    return images, labels, scores

#video score = mean frame score, basically the idea is from get_test_metrics.
def video_auc(images, labels, scores):
    from sklearn.metrics import roc_auc_score

    by = {}
    for p, l, s in zip(images, labels, scores):
        by.setdefault(p.rsplit("/", 2)[-2] if "/" in p else p, []).append((l, s))
        
    #basically label video and get the mean of its frame scores (temporal pooling iirc)
    vy = [v[0][0] for v in by.values()]
    vs = [float(np.mean([s for _, s in v])) for v in by.values()]
    
    if len(set(vy)) < 2 or len(set(labels)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(vy, vs)), float(roc_auc_score(labels, scores))
