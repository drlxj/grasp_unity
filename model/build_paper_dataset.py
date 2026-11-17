#!/usr/bin/env python3
"""
The training data of the paper, rebuilt from preprocess_all_dataset.py's output.

Two steps turn the locally preprocessed dataset into what the paper's checkpoints were
trained on; both were read off those checkpoints, as no script for them was handed over:

1. The hand in the object's frame. subject_joints_pos_rel2wrist becomes O^T h, with O the
   object_orientation and h the joints about the wrist, without subtracting the object
   translation. The mean hand input recovered from the first BatchNorm of the paper's dual
   checkpoint matches this frame (cosine 0.986), and with it the paper's checkpoints score
   AUC 0.90 on our validation split instead of 0.67.
2. Every positive (features_ir_1_oor_1_*) three times: the file itself plus _dup1 and
   _dup2, hard links to it. With the copies, the paper's checkpoints give the paper's
   table (dual: accuracy 0.816, precision 0.821, recall 0.813); the paper reports 7272
   positives against 2423 x 3 = 7269 here. Rotated copies (augment_positives.py) lower
   the paper checkpoint's recall to 0.67, so the copies the paper used look like plain
   duplicates to the model.

The object stays as it is (point cloud and BPS posed by O, as the paper's checkpoints
expect). in_reach_subject_joints_pos_rel2wrist and subject_joints_rot move into the object
frame as well, so every hand array of a file is in one frame; hand_frame = "object" marks
the files. not_sure/ is left out, as training never reads it.

Run from model/:
    python build_paper_dataset.py      # ../dataset/preprocessed_dataset_full -> ../dataset/preprocessed_dataset_paper
"""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

POSITIVE = "features_ir_1_oor_1_"


def to_object_frame(d):
    """The npz arrays of `d` with every hand array rotated by O^T."""
    out = {k: d[k] for k in d.files}
    O = d["object_orientation"].astype(np.float32)
    rows = lambda a: (a.astype(np.float32) @ O).astype(np.float32)  # each row p -> O^T p

    out["subject_joints_pos_rel2wrist"] = rows(d["subject_joints_pos_rel2wrist"])
    if d["in_reach_subject_joints_pos_rel2wrist"].dtype != object:  # None except for positives
        out["in_reach_subject_joints_pos_rel2wrist"] = rows(d["in_reach_subject_joints_pos_rel2wrist"])
    # 6D joint rotations: the first two columns of each joint's 3x3, stored row by row (3, 2)
    rot6 = d["subject_joints_rot"].reshape(-1, 3, 2)
    out["subject_joints_rot"] = np.einsum("ji,njk->nik", O, rot6).reshape(-1, 6).astype(np.float32)
    out["hand_frame"] = np.array("object")
    return out


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(args):
    src_root, dst_root = args.input.resolve(), args.output.resolve()
    if dst_root.exists() and any(dst_root.iterdir()):
        raise SystemExit(f"{dst_root} is not empty; remove it or pick another -o")

    files = sorted(p for p in src_root.rglob("*.npz") if p.relative_to(src_root).parts[0] != "not_sure")
    n_pos = n_dup = 0
    for src in tqdm(files, ncols=80):
        dst = dst_root / src.relative_to(src_root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dst, **to_object_frame(np.load(src, allow_pickle=True)))
        if src.name.startswith(POSITIVE):
            n_pos += 1
            for k in range(1, args.copies):
                link_or_copy(dst, dst.with_name(f"{dst.stem}_dup{k}.npz"))
                n_dup += 1
    print(f"{len(files)} files in the object frame, {n_pos} positives + {n_dup} copies -> {dst_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", type=Path, default=Path("../dataset/preprocessed_dataset_full"))
    parser.add_argument("-o", "--output", type=Path, default=Path("../dataset/preprocessed_dataset_paper"))
    parser.add_argument("--copies", type=int, default=3, help="times each positive appears, itself included")
    main(parser.parse_args())
