#!/usr/bin/env python3
"""
MANO hands for the negatives (Demo 3, a trial look): each clip's 21 recorded joints
(core/export_negatives.py) fitted with the MANO right hand, for blender/render_negatives.py
--hand mano to draw as a mesh in place of the skeleton.

The fit moves MANO's joints onto the recorded ones: the hand's turn, place and overall
size, its 45 joint rotations and its 10 shape values, the last two held near MANO's
mean hand. The recorded joints say nothing of the palm's thickness or the fingers'
girth, nor of a finger's roll about its own length: those are MANO's average.

The MANO model files are not in this repository (their licence forbids it): download
mano_v1_2.zip from mano.is.tue.mpg.de and unzip it next to grasp_unity/, or point
--mano at its models/ folder. The official pickles hold chumpy arrays; they are read
here without chumpy.

Writes <scenes>/mano.npz: faces (F, 3), the wrist closed, and, per object, verts_<object> (779, 3) and
joints_<object> (21, 3), in the clip's frame (the world's axes, relative to the wrist,
as the clip's hand).

Usage (grasping env, from visualization/):
  python core/fit_mano.py [--scenes <scenes_negatives>] [--mano <mano models dir>]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

import smplx  # noqa: E402
from smplx.utils import Struct  # noqa: E402

# MANO's 16 joints (wrist; index, middle, little, ring, thumb, three each) and the five
# fingertips (smplx's vertex ids), in the dataset's order: wrist, then thumb, index,
# middle, ring, little, base to tip.
TIPS = dict(thumb=744, index=320, middle=443, ring=554, little=671)
ORDER = [0, 13, 14, 15, "thumb", 1, 2, 3, "index", 4, 5, 6, "middle", 10, 11, 12, "ring", 7, 8, 9, "little"]
PALM = [0, 5, 9, 13, 17]
POSE_PRIOR = 1e-6   # pull towards MANO's mean pose, per squared radian
SHAPE_PRIOR = 1e-6  # pull towards MANO's mean shape


class _Chumpy:
    """Stands in for a chumpy object while unpickling: keeps its state."""
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.state = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return type(name, (_Chumpy,), {})
        return super().find_class(module, name)


def _array(v):
    """A chumpy Ch or Select as the numpy array it stands for."""
    if not isinstance(v, _Chumpy):
        return v
    s = v.state
    if "idxs" in s:  # Select: a's values at idxs
        return np.asarray(_array(s["a"])).ravel()[s["idxs"]].reshape(s["preferred_shape"])
    return np.asarray(s["x"])


def load_mano(models_dir, right=True):
    path = Path(models_dir) / ("MANO_RIGHT.pkl" if right else "MANO_LEFT.pkl")
    with open(path, "rb") as f:
        data = {k: _array(v) for k, v in _Unpickler(f, encoding="latin1").load().items()}
    return smplx.MANO(str(path), is_rhand=right, data_struct=Struct(**data), use_pca=False, flat_hand_mean=False)


def kabsch(p, q):
    """The rotation best turning centred p onto centred q."""
    u, _, vt = np.linalg.svd((p - p.mean(0)).T @ (q - q.mean(0)))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def axis_angle(r):
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    if angle < 1e-6:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def fit(mano, target, steps=(400, 3000)):
    """MANO fitted to `target` (21, 3): its vertices, its joints, and the mean joint error (m)."""
    target = torch.tensor(target, dtype=torch.float32)

    def run(orient, pose, betas, transl, log_scale):
        out = mano(global_orient=orient, hand_pose=pose, betas=betas)
        v = out.vertices[0]
        j = [out.joints[0, k] if isinstance(k, int) else v[TIPS[k]] for k in ORDER]
        s = log_scale.exp()
        return v * s + transl, torch.stack(j) * s + transl

    zero = run(torch.zeros(1, 3), torch.zeros(1, 45), torch.zeros(1, 10), torch.zeros(3), torch.zeros(1))[1].detach().numpy()
    tgt = target.numpy()
    size = np.linalg.norm(tgt[PALM] - tgt[PALM].mean(0), axis=1).mean() / np.linalg.norm(zero[PALM] - zero[PALM].mean(0), axis=1).mean()
    orient = torch.tensor(axis_angle(kabsch(zero[PALM], tgt[PALM]))[None], dtype=torch.float32, requires_grad=True)
    pose = torch.zeros(1, 45, requires_grad=True)
    betas = torch.zeros(1, 10, requires_grad=True)
    log_scale = torch.tensor([np.log(size)], dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        j0 = run(orient, pose, betas, torch.zeros(3), log_scale)[1]
    transl = (target[PALM].mean(0) - j0[PALM].mean(0)).clone().requires_grad_(True)

    # First the hand as a whole onto the palm, then everything onto every joint.
    for stage, (n, params, joints) in enumerate(((steps[0], [orient, transl, log_scale], PALM),
                                                  (steps[1], [orient, transl, log_scale, pose, betas], list(range(21))))):
        opt = torch.optim.Adam(params, lr=0.01)
        for _ in range(n):
            opt.zero_grad()
            _, j = run(orient, pose, betas, transl, log_scale)
            loss = ((j[joints] - target[joints]) ** 2).sum(-1).mean()
            if stage:
                loss = loss + POSE_PRIOR * (pose ** 2).sum() + SHAPE_PRIOR * (betas ** 2).sum()
            loss.backward()
            opt.step()
    with torch.no_grad():
        v, j = run(orient, pose, betas, transl, log_scale)
    err = (j - target).norm(dim=-1)
    return v.numpy(), j.numpy(), err.numpy()


def wrist_cap(faces):
    """
    MANO is open at the wrist, and the eye looks in through it: the faces closing that
    hole, as a fan about one more vertex (index len(verts), at the hole's middle), wound
    as the faces beside them. And the hole's vertices, to place that one by.
    """
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected = {}
    for a, b in edges:
        undirected.setdefault((min(a, b), max(a, b)), []).append((a, b))
    border = [pairs[0] for pairs in undirected.values() if len(pairs) == 1]
    centre = faces.max() + 1
    cap = np.array([[b, a, centre] for a, b in border], np.int32)
    return cap, np.unique(np.array(border).ravel())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", type=Path, default=paths.BLENDER_OUT / "scenes_negatives")
    p.add_argument("--mano", type=Path, default=paths.MANO_MODELS)
    args = p.parse_args()
    spec = json.loads((args.scenes / "negatives.json").read_text(encoding="utf-8"))
    mano = load_mano(args.mano, right=True)
    faces = mano.faces.astype(np.int32)
    cap, rim = wrist_cap(faces)
    out = dict(faces=np.concatenate([faces, cap]))
    for c in spec["clips"]:
        v, j, err = fit(mano, np.array(c["hand"]))
        print(f"  {c['object']:<10} joints off by {err.mean() * 100:.2f} cm on average, {err.max() * 100:.2f} cm at most")
        out[f"verts_{c['object']}"], out[f"joints_{c['object']}"] = np.vstack([v, v[rim].mean(0)]), j
    np.savez(args.scenes / "mano.npz", **out)
    print(f"wrote {args.scenes / 'mano.npz'}")


if __name__ == "__main__":
    main()
