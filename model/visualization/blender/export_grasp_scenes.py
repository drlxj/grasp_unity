#!/usr/bin/env python3
"""
The grasp stages' scenes, written out for Blender as plain arrays its own Python can read.

Two sets of cells, one column per object and one grasp per cell:

  showcase   the grasp figure: render_showcase_rows.row_grasps' eight objects, one per
             cluster of the paper, and down each column its five distinct grasps
  all        the whole dataset: all 30 objects, grouped by the paper's eight clusters,
             and down each column every participant's in-reach grasp of it at every
             orientation (19 x 3), ordered so that similar grasps sit together

Every cell carries both of its trial's postures: `hand`, the in-reach grasp, and
`hand_oor`, the out-of-reach gesture made before it, aligned with it the way the paper
compares them (compute_pose_offsets.py): wrist on wrist, by translation only, so
`offset_cm`, each joint's distance between the two, is that trial's row of
pose_offsets.csv.

Blender cannot import torch or aitviewer, so the choosing happens here, in the grasping
environment, and render_grasps.py only lays out and draws what it is given. Every cell
is already in its object's own frame (in_object_frame), the object centred on the
origin in its default orientation, so placing a cell on the stage is a translation.
Everything stays in the dataset's frame (y up, metres); the one change of axes to
Blender's z-up lives in render_grasps.py.

The scene also names the overview video's highlights (CLOSEUPS, SWAPS): the cells it
closes in on, and the sessions whose frozen posture it shows meeting replacement
objects, each replacement carried into its session's cell the way the out-of-reach
hand is, wrist on the in-reach wrist by translation only.

Writes <out>/scene.json (the columns, their cells and each cell's provenance, and the
highlights) and <out>/<object>.npz (each object's mesh, once).

Usage (grasping env):
  python export_grasp_scenes.py --set showcase
  python export_grasp_scenes.py --set all
  python export_grasp_scenes.py --set all --highlights-only   # redo just the highlights
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VIS_DIR = HERE.parent
if str(VIS_DIR) not in sys.path:
    sys.path.insert(0, str(VIS_DIR))

import render_showcase_rows as rows  # also puts model/ on sys.path

import dataset_utils
import visualize_collected_data as viz
from org_style import OFFSET_MAX_CM, OFFSET_RAMP, VERDICT_HEX, verdict_of

OUT_ROOT = rows.DEFAULT_OUT / "blender"

# The paper's eight clusters of the 30 objects (Silhouette method on the similarity
# matrix), in the paper's order. The paper's list leaves out the cup; its text groups
# the cup with the mug, wineglass and water bottle, so it goes in cluster 2 here.
CLUSTERS = (
    ("bowl", "spherelarge"),
    ("alarmclock", "crackerbox", "apple", "cup", "mug", "waterbottle", "wineglass"),
    ("eyeglasses", "scissors", "watch"),
    ("camera", "pottedmeatcan"),
    ("headphones", "teapot"),
    ("banana", "binoculars", "flashlight", "spheresmall", "stapler", "toothpaste"),
    ("fryingpan", "hammer", "knife"),
    ("disklid", "gamecontroller", "mouse", "plate", "smartphone"),
)

# The overview video's highlights, named by session like render_showcase_rows' picks so
# that a re-export, which may reorder the rows, keeps them.
CLOSEUPS = (
    # A typical offset on an object whose shape says how to hold it: a mug held by its
    # handle, 1.95 cm on average against the median cell's 2.17 -- the posture barely
    # changes once the mug is within reach.
    "s20/mug/20250801_170419/all_trials.json",
    # A large one on an object whose size is hard to judge from afar: the flat lid has
    # the largest mean offset of the 30 objects (3.35 cm), and this cell's 4.48 cm is at
    # the 90th percentile of all cells. Out of reach the hand opens wide over the lid;
    # within reach it comes down to pinch the knob.
    "s4/disklid/20250724_102925/all_trials.json",
)
# Sessions whose frozen posture meets replacement objects, one of each outcome, in
# render_showcase_rows' order: the paper figure's negatives row.
SWAPS = (rows.SHOWCASE["negatives"],)


def oor_hand(trial, still):
    """
    The trial's out-of-reach posture in its in-reach cell: carried by the same turn and
    shift that in_object_frame gave the in-reach hand, so the one change between the two
    is the posture itself. Both postures are wrist-relative in the same world axes, so
    their wrists meet, and nothing is rotated to match the other.
    """
    turn = still.obj_rot[0] @ trial.obj_rot[trial.ir_frame].T  # reference @ rot.T, as in_object_frame
    wrist = still.hand[0][0]  # where the in-reach wrist landed; both hands have theirs at 0
    return trial.hand[trial.oor_frame] @ turn.T + wrist


def cell(grasp, still, **extra):
    oor = oor_hand(grasp["trial"], still)
    return dict(subject=grasp["subject"],
                rel_path=Path(grasp["path"]).relative_to(rows.ORG_DATASET).as_posix(),
                hand=still.hand[0].round(6).tolist(),
                hand_oor=oor.round(6).tolist(),
                offset_cm=(np.linalg.norm(oor - still.hand[0], axis=1) * 100).round(3).tolist(),
                oor_frame=grasp["trial"].oor_frame, ir_frame=grasp["trial"].ir_frame,
                obj_rot=still.obj_rot[0].round(6).tolist(),
                obj_trans=still.obj_trans[0].round(6).tolist(), **extra)


def locate(columns, rel_path):
    """(column, cell) of the session's target grasp, or (None, None) if not in this set."""
    for column in columns:
        for c in column["cells"]:
            if c["rel_path"] == rel_path:
                return column, c
    return None, None


def replacement(c, path, index, sources, out_dir):
    """
    One replacement object of a session, in its session's cell. Out of reach it is shown
    standing where the session's own object stands, centred on the cell, turned as it
    was presented; where it was brought within reach, it is also given where it was then
    held, relative to a wrist set on the cell's in-reach wrist, and that frozen hand.
    """
    target = dataset_utils.load_trial(path, 0, sources)
    trial = dataset_utils.load_trial(path, index, sources)
    turn = np.asarray(c["obj_rot"]) @ target.obj_rot[target.ir_frame].T  # the cell's, as oor_hand
    wrist = np.asarray(c["hand"][0])
    verts = np.asarray(trial.entry["verts"])
    rot_far = turn @ trial.obj_rot[trial.oor_frame]
    save_mesh(out_dir, trial.object_name, trial.entry)
    verdict = verdict_of(trial.oor_label, trial.ir_label)
    reached = trial.ir_frame is not None
    entry = dict(trial=index, object=trial.object_name, verdict=verdict, color=VERDICT_HEX[verdict],
                 oor_mark=rows.mark(trial.oor_label), ir_mark=rows.mark(trial.ir_label) if reached else None,
                 obj_rot_oor=rot_far.round(6).tolist(),
                 obj_trans_oor=(-rot_far @ ((verts.min(axis=0) + verts.max(axis=0)) / 2)).round(6).tolist())
    if reached:
        f = trial.ir_frame
        hand = trial.hand[f] @ turn.T + wrist
        entry.update(obj_rot=(turn @ trial.obj_rot[f]).round(6).tolist(),
                     obj_trans=(trial.obj_trans[f] @ turn.T + wrist).round(6).tolist(),
                     hand=hand.round(6).tolist())
        drift = np.linalg.norm(hand - np.asarray(c["hand"]), axis=1).mean() * 100
        print(f"    {trial.object_name:<15} {verdict:<18} frozen hand {drift:.1f} cm from the cell's on average")
    else:
        print(f"    {trial.object_name:<15} {verdict:<18} not brought within reach")
    return entry


def highlights(columns, out_dir, sources):
    """The close-ups and replacement sessions found in these columns, as scene entries."""
    from matplotlib import font_manager

    closeups = []
    for rel_path in CLOSEUPS:
        column, c = locate(columns, rel_path)
        if c is not None:
            closeups.append(dict(object=column["object"], row=c["row"], rel_path=rel_path,
                                 mean_offset_cm=round(float(np.mean(c["offset_cm"][1:])), 3)))
    swaps = []
    for pick in SWAPS:
        column, c = locate(columns, pick["rel_path"])
        if c is None:
            continue
        print(f"  replacements in {column['object']} row {c['row']} ({pick['rel_path']})")
        path = rows.ORG_DATASET / pick["rel_path"]
        swaps.append(dict(object=column["object"], row=c["row"], rel_path=pick["rel_path"],
                          replacements=[replacement(c, path, pick["trials"][key], sources, out_dir)
                                        for key, _ in rows.OUTCOMES]))
    # The marks' font: DejaVu Sans, as rows.font, which has the check and cross glyphs.
    return dict(closeups=closeups, swaps=swaps, mark_font=font_manager.findfont("DejaVu Sans"))


def save_mesh(out_dir, object_name, entry):
    np.savez_compressed(out_dir / f"{object_name}.npz", verts=np.asarray(entry["verts"], dtype=np.float32),
                        faces=np.asarray(entry["faces"], dtype=np.int32))


def showcase_columns(out_dir, sources):
    """The grasp figure's columns: five distinct grasps of each cluster's representative."""
    columns = []
    for cluster, object_name in enumerate(rows.GRASP_OBJECTS, start=1):
        grasps = [g for g in rows.object_grasps(object_name, sources) if rows.in_contact(g["still"])]
        chosen = rows.distinct_grasps(grasps, rows.GRASP_ROWS, symmetric=object_name in rows.SYMMETRIC_OBJECTS)
        save_mesh(out_dir, object_name, chosen[0][0]["trial"].entry)
        columns.append(dict(object=object_name, cluster=cluster,
                            cells=[cell(g, g["still"], share=round(share, 3)) for g, share in chosen]))
        print(f"  {object_name:<15} {len(grasps)} grasps in contact; rows cover "
              + ", ".join(f"{share:.0%}" for _, share in chosen))
    return columns


def similarity_order(postures):
    """
    The order that puts similar grasps next to each other, for (n, 21, 3) postures.

    Grasps are compared as the paper compares them: the hand's joints relative to the
    wrist, and between two grasps the mean over joints of the Euclidean distance between
    matching joints. Average-linkage clustering of that distance matrix, with its leaves
    put in the order that keeps neighbours closest (optimal leaf ordering), gives the
    order. The wrist is the origin of every posture, so it adds nothing to any distance
    and is left out of the mean; leaving it in would scale every distance alike.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    X = np.asarray(postures)[:, 1:]
    D = squareform(np.linalg.norm(X[:, None] - X[None], axis=-1).mean(axis=-1), checks=False)
    return leaves_list(optimal_leaf_ordering(linkage(D, method="average"), D))


def all_columns(out_dir, sources):
    """Every object's every in-reach target grasp, similar grasps together."""
    columns = []
    for cluster, members in enumerate(CLUSTERS, start=1):
        for object_name in members:
            grasps = rows.object_grasps(object_name, sources)
            postures = [g["trial"].hand[g["trial"].ir_frame] for g in grasps]
            order = similarity_order(postures)
            save_mesh(out_dir, object_name, grasps[0]["trial"].entry)
            touching = [rows.in_contact(g["still"]) for g in grasps]
            columns.append(dict(object=object_name, cluster=cluster,
                                cells=[cell(grasps[i], grasps[i]["still"], in_contact=bool(touching[i]))
                                       for i in order]))
            print(f"  cluster {cluster}  {object_name:<15} {len(grasps)} grasps "
                  f"({len(grasps) - sum(touching)} not within {rows.CONTACT_CM:g} cm of the object)", flush=True)
    return columns


def export(out_dir, which, sources):
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = (showcase_columns if which == "showcase" else all_columns)(out_dir, sources)
    for column in columns:
        for r, c in enumerate(column["cells"], start=1):
            c["row"] = r
    # The out-of-reach hand's look where both are drawn: row_pose_gap's ghost, and its
    # offset ramp for tinting each in-reach joint by how far it moved.
    ghost = dict(hex="#{:02x}{:02x}{:02x}".format(*(round(c * 255) for c in rows.GHOST_RGBA[:3])),
                 scale=rows.GHOST_SCALE)
    scene = dict(camera=dict(azimuth=rows.GRASP_CAMERA[0], elevation=rows.GRASP_CAMERA[1]),
                 joint_radius=viz.JOINT_RADIUS, bone_radius=viz.BONE_RADIUS,
                 ghost=ghost, offset_ramp=list(OFFSET_RAMP), offset_max_cm=OFFSET_MAX_CM,
                 skeleton=dataset_utils.HAND_SKELETON_LINES, columns=columns,
                 **highlights(columns, out_dir, sources))
    with open(out_dir / "scene.json", "w", encoding="utf-8") as f:
        json.dump(scene, f)
    print(f"wrote {sum(len(c['cells']) for c in columns)} cells in {len(columns)} columns to {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=("showcase", "all"), default="showcase")
    p.add_argument("--out-dir", type=Path, help="default: <outputs>/blender/scenes_<set>")
    p.add_argument("--highlights-only", action="store_true",
                   help="recompute only the highlights of an existing scene.json")
    args = p.parse_args()
    out_dir = args.out_dir or OUT_ROOT / f"scenes_{args.set}"
    if args.highlights_only:
        scene = json.loads((out_dir / "scene.json").read_text(encoding="utf-8"))
        scene.update(highlights(scene["columns"], out_dir, dataset_utils.load_object_sources()))
        (out_dir / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
        print(f"rewrote the highlights of {out_dir / 'scene.json'}")
        return
    export(out_dir, args.set, dataset_utils.load_object_sources())


if __name__ == "__main__":
    main()
