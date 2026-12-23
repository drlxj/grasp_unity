#!/usr/bin/env python3
"""
Preprocess the raw ORG_dataset into the training/evaluation dataset used in the paper:
  - all 6 hand-object pairs per trial
  - hand coordinates rotated into the object frame (O^T h)
  - positive samples hard-link duplicated x3 (original + _dup1 + _dup2)

Usage:
    python preprocess_data.py E:/PythonCodes/grasp_unity/dataset
    python preprocess_data.py E:/PythonCodes/grasp_unity/dataset --out E:/PythonCodes/grasp_unity/dataset/preprocessed_dataset_paper
"""
import argparse
from pathlib import Path

from point_and_grasp.data.preprocess import preprocess_dataset


def main(args):
    raw = args.raw or args.data_root / "ORG_dataset"
    out = args.out or args.data_root / "preprocessed_dataset"
    preprocess_dataset(raw, out, copies=args.copies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path, help="Folder containing ORG_dataset/; output is written next to it by default")
    parser.add_argument("--raw", type=Path, help="Raw ORG_dataset path (default: <data_root>/ORG_dataset)")
    parser.add_argument("--out", type=Path, help="Output folder (default: <data_root>/preprocessed_dataset)")
    parser.add_argument("--copies", type=int, default=3, help="Total copies per positive sample, original included (default: 3)")
    main(parser.parse_args())
