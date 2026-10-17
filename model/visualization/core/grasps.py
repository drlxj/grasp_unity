"""
Every participant's in-reach grasp of an object, centred on it -- in the object's own
frame (turned about the vertical so the object sits in its default orientation) or as
the participant saw it -- and the tools to tell which of them touch it and which kinds
of grasp they fall into.
"""
import sys

import numpy as np

import paths
import dataset_utils

# The same from every side about the vertical, so grasps are compared side-independently.
SYMMETRIC_OBJECTS = {"bowl", "apple"}
CONTACT_CM = 3.0       # a grasp counts only with some joint this close to the surface
MIN_KIND_SIZE = 2      # a kind of grasp needs this many members to be shown
# A session counts as the default orientation when its object is within this much of it.
DEFAULT_TOLERANCE_DEG = 2.0


def load_sessions(subject, object_name, sources):
    """(path, target trial) for each of this participant's sessions with this object."""
    session_paths = sorted((paths.ORG_DATASET / subject / object_name).glob("*/all_trials.json"))
    return [(path, dataset_utils.load_trial(path, 0, sources)) for path in session_paths]


def object_centre(trial, frame):
    """The centre of the object's bounding box at this frame, wrist-relative."""
    verts = np.asarray(trial.entry["verts"])
    return trial.obj_rot[frame] @ ((verts.min(axis=0) + verts.max(axis=0)) / 2) + trial.obj_trans[frame]


def yaw_between(rot_a, rot_b):
    """Degrees the object turned about the vertical from rot_a to rot_b."""
    turn = rot_b @ rot_a.T
    return float(np.degrees(np.arctan2(turn[0, 2], turn[2, 2])))


def object_grasps(object_name, sources, frame="object"):
    """
    Every participant's in-reach grasp of the object, centred on the object. With frame
    "object", turned into its default orientation's frame, so the object is the same in
    every grasp and the hands come from all sides; with "participant", as recorded, in
    the world's axes, so every hand reaches out from the participant and the object is
    turned as it was presented. Each grasp also carries `yaw`, the degrees its session's
    object was turned from the default orientation (0 for the default itself).
    """
    subjects = sorted(p.name for p in paths.ORG_DATASET.iterdir() if p.is_dir())
    sessions = {s: load_sessions(s, object_name, sources) for s in subjects}
    reference = default_orientation(object_name, sessions)
    return [dict(path=path, trial=trial, subject=subject,
                 yaw=yaw_between(reference, trial.obj_rot[trial.ir_frame]),
                 still=in_object_frame(trial, trial.ir_frame,
                                       reference if frame == "object" else trial.obj_rot[trial.ir_frame]))
            for subject, trials in sessions.items() for path, trial in trials]


def default_orientation(object_name, sessions):
    """
    The object's default orientation: the one (nearly) every participant was shown. Each
    saw it once, alongside two orientations turned by amounts of their own, so it is the
    rotation that recurs across participants -- in all of them for most objects, in 18
    of 19 for the bowl. Any common orientation would serve as the frame, since all of
    them differ only in yaw; the default is simply the natural one to show.
    """
    rotations = {s: [t.obj_rot[t.ir_frame] for _, t in trials] for s, trials in sessions.items()}
    candidates = [r for rs in rotations.values() for r in rs]
    shared = [sum(any(abs(yaw_between(c, r)) < DEFAULT_TOLERANCE_DEG for r in rs) for rs in rotations.values())
              for c in candidates]
    best = int(np.argmax(shared))
    if shared[best] <= len(rotations) / 2:
        sys.exit(f"No orientation of the {object_name} is shared by most of {', '.join(sessions)}")
    return candidates[best]


def in_object_frame(trial, frame, reference):
    """
    One frame of a trial turned about the vertical so the object sits at `reference`,
    centred on the origin, with the hand carried round with it. With the frame's own
    rotation as `reference` nothing turns: the trial is only centred.
    """
    rot = trial.obj_rot[frame]
    turn = reference @ rot.T  # a turn about the vertical: the presets differ only in yaw
    centre = object_centre(trial, frame)
    return trial._replace(hand=((trial.hand[frame] - centre) @ turn.T)[np.newaxis],
                          obj_rot=reference[np.newaxis],
                          obj_trans=((trial.obj_trans[frame] - centre) @ turn.T)[np.newaxis])


def in_contact(still):
    """
    Whether the hand touches the object: some joint within CONTACT_CM of its surface.
    Skeleton joints sit inside the finger, so a grasp never quite reaches zero; a hand
    further off than this is a tracking fault or a grasp that was never closed.
    """
    from scipy.spatial import cKDTree

    verts = np.asarray(still.entry["verts"])
    surface = verts @ still.obj_rot[0].T + still.obj_trans[0]
    nearest, _ = cKDTree(surface).query(still.hand[0])
    return nearest.min() * 100 < CONTACT_CM


def grasp_descriptor(still, symmetric):
    """
    The hand's joints in the object's frame, (21, 3). For an object that is the same from
    every side, the hand is first swung round the vertical to one common side, so that
    the same grasp taken from two sides counts as the same grasp.
    """
    hand = still.hand[0]
    if symmetric:
        angle = -np.arctan2(hand[0, 0], hand[0, 2])  # bring the wrist to azimuth 0
        c, s = np.cos(angle), np.sin(angle)
        hand = hand @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]).T
    return hand


def distinct_grasps(grasps, n, *, symmetric):
    """
    The n commonest kinds of grasp, as (most typical member, share of all grasps).

    Grasps are compared by mean joint distance in the object's frame and grouped by
    average-linkage clustering, cut at the fewest clusters that yield n kinds of at least
    MIN_KIND_SIZE members -- a grasp nobody else made is more likely a tracking fault than
    a way of holding the object. Each kind is shown by its medoid, the member closest on
    average to the rest, rather than an average hand, which would be no one's grasp.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    X = np.stack([grasp_descriptor(g["still"], symmetric) for g in grasps])
    D = np.linalg.norm(X[:, None] - X[None], axis=-1).mean(axis=-1)
    tree = linkage(squareform(D, checks=False), method="average")
    for cut in range(n, len(grasps) + 1):
        labels = fcluster(tree, t=cut, criterion="maxclust")
        kinds = [np.flatnonzero(labels == k) for k in np.unique(labels)]
        kinds = sorted((k for k in kinds if len(k) >= MIN_KIND_SIZE), key=len, reverse=True)
        if len(kinds) >= n:
            break
    chosen = []
    for members in kinds[:n]:
        medoid = members[np.argmin(D[np.ix_(members, members)].sum(axis=1))]
        chosen.append((grasps[medoid], len(members) / len(grasps)))
    return chosen
