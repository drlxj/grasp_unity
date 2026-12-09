#!/usr/bin/env python3
"""
Preprocess the Unity data collection into the four datasets of configs/hands_local*.toml.

    <data_root>/ORG_dataset/<user>/<object>/**/all_trials.json      the raw captures (input)
    <data_root>/preprocessed_dataset          --form target   target pair only        hands_local.toml
    <data_root>/preprocessed_dataset_full     --form full     all 6 pairs             hands_local_full.toml
    <data_root>/preprocessed_dataset_aug      --form aug      full, positives x3 by rotation   hands_local_aug.toml
    <data_root>/preprocessed_dataset_paper    --form paper    full, hand in the object frame,
                                                              positives x3 (the paper's data)  hands_local_paper.toml

aug and paper are built from full, which is made first if it is not there yet.
The steps are in popup/data/preprocess_{unity,augment,paper}.py.

    python preprocess_data.py E:/PythonCodes/grasp_unity/dataset --form full
    python preprocess_data.py E:/PythonCodes/grasp_unity/dataset --form all
    python preprocess_data.py D --form aug --seed 0 --n-rotation 3
"""
import argparse
from pathlib import Path

FOLDERS = {
    "target": "preprocessed_dataset",
    "full": "preprocessed_dataset_full",
    "aug": "preprocessed_dataset_aug",
    "paper": "preprocessed_dataset_paper",
}


def main(args):
    from popup.data.preprocess_augment import preprocess_augment
    from popup.data.preprocess_paper import preprocess_paper
    from popup.data.preprocess_unity import preprocess_unity

    raw = args.raw or args.data_root / "ORG_dataset"
    out = {form: args.data_root / name for form, name in FOLDERS.items()}
    forms = list(FOLDERS) if args.form == "all" else [args.form]

    def has_npz(path):
        return path.is_dir() and any(path.rglob("*.npz"))

    for form in forms:
        print(f"== {form} -> {out[form]}")
        if form in ("target", "full"):
            if has_npz(out[form]):
                print(f"{out[form]} already has npz files; remove it to rebuild")
                continue
            preprocess_unity(raw, out[form], target_only=form == "target")
        else:
            if not has_npz(out["full"]):
                print(f"== full -> {out['full']} (needed by {form})")
                preprocess_unity(raw, out["full"])
            if form == "aug":
                preprocess_augment(out["full"], out["aug"], args.n_rotation, args.seed)
            else:
                preprocess_paper(out["full"], out["paper"], args.copies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path, help="folder with ORG_dataset/; the datasets are written next to it")
    parser.add_argument("--form", choices=[*FOLDERS, "all"], default="full")
    parser.add_argument("--raw", type=Path, help="the raw captures, if not <data_root>/ORG_dataset")
    parser.add_argument("--n-rotation", type=int, default=3, help="aug: copies per positive, the original included")
    parser.add_argument("--seed", type=int, default=0, help="aug: seed of the rotations")
    parser.add_argument("--copies", type=int, default=3, help="paper: times each positive appears, itself included")
    main(parser.parse_args())
