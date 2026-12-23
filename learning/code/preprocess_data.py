#!/usr/bin/env python3
"""
Preprocess the raw ORG_dataset into the training/evaluation dataset used in the paper:
  - all 6 hand-object pairs per trial
  - hand coordinates rotated into the object frame (O^T h)
  - positive samples hard-link duplicated x3 (original + _dup1 + _dup2)

Usage:
    python preprocess_data.py                     # <repo>/dataset/ORG_dataset -> <repo>/dataset/preprocessed_dataset_paper
    python preprocess_data.py D:/my_data          # the same two folders under D:/my_data
    # captures you recorded yourself with Unity (DataCollection scene):
    python preprocess_data.py --raw ../../collected_data --out ../../dataset/preprocessed_collected_data
"""
import argparse
from pathlib import Path

from point_and_grasp.data.preprocess import preprocess_dataset

REPO_DATASET = Path(__file__).resolve().parents[2] / "dataset"


def main(args):
    raw = args.raw or args.data_root / "ORG_dataset"
    out = args.out or args.data_root / "preprocessed_dataset_paper"
    preprocess_dataset(raw, out, copies=args.copies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path, nargs="?", default=REPO_DATASET,
                        help="Folder containing ORG_dataset/; output is written next to it by default (default: <repo>/dataset)")
    parser.add_argument("--raw", type=Path, help="Raw ORG_dataset path (default: <data_root>/ORG_dataset)")
    parser.add_argument("--out", type=Path, help="Output folder (default: <data_root>/preprocessed_dataset_paper)")
    parser.add_argument("--copies", type=int, default=3, help="Total copies per positive sample, original included (default: 3)")
    main(parser.parse_args())
