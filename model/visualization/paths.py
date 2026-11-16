"""
Where things are, for every script under visualization/ that runs in the grasping env.

A script puts this folder on sys.path (from its own location, however deep it sits) and
imports this module first; importing it puts model/ on sys.path as well, for
dataset_utils, aitviewer_utils and app/. Blender's scripts need neither: they import
org_style alone.
"""
import sys
from pathlib import Path

VIS_DIR = Path(__file__).resolve().parent
MODEL_DIR = VIS_DIR.parent
ORG_DATASET = MODEL_DIR.parent / "dataset" / "ORG_dataset"

OUTPUTS = MODEL_DIR / "outputs" / "org_dataset"
TRIALS_CSV = OUTPUTS / "trials.csv"            # core/scan_org_dataset.py
OFFSETS_CSV = OUTPUTS / "legacy" / "pose_offsets.csv"  # legacy/compute_pose_offsets.py
BLENDER_OUT = OUTPUTS / "showcase" / "blender"
# MANO (mano.is.tue.mpg.de), not in the repository: mano_v1_2.zip unzipped next to grasp_unity/.
MANO_MODELS = MODEL_DIR.parent.parent / "mano_v1_2" / "mano_v1_2" / "models"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))
