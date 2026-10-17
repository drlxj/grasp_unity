"""
Every trial the demos single out, in one place. Sessions are named by path rather than by
row, so a re-export that reorders the rows keeps them; the reasons for each choice live
here too, since the code that picked them is not re-run.
"""
import paths
from org_style import verdict_of

# The showcase stage: one representative object per cluster of the paper (the clusters
# themselves are in export_grasp_scenes.CLUSTERS), and how many distinct grasps of each.
SHOWCASE_OBJECTS = ("bowl", "mug", "scissors", "camera", "teapot", "banana", "hammer",
                    "gamecontroller")  # clusters 1-8; cluster 2 could equally be the apple
SHOWCASE_ROWS = 5

# Cells the video closes in on, going from out of reach to in reach.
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

# A replacement session shows its replacement objects in this order, one of each
# outcome, as (key, org_style verdict). Named by what was recorded, not by why: the data
# holds the two judgements, never the reason an object accepted at a distance then
# failed in reach.
OUTCOMES = (("oor_no", "incompatible"),
            ("oor_yes_ir_yes", "compatible"),
            ("oor_yes_ir_no", "wrong orientation"))

# Sessions whose frozen posture meets replacement objects, with the trial (1-5) that
# shows each outcome, in the order they are shown: the posture's own object first (trial
# 0, positive by construction), then the replacements. The negatives close-ups' session:
# a posture formed for the mug; a cracker box accepted, a stapler turned down at a
# distance, a flashlight accepted and then failed in reach. (The only mug session with a
# cracker box accepted; none pairs an accepted cracker box with a knife turned down.)
SWAPS = (dict(rel_path="s10/mug/20250729_102716/all_trials.json",
              trials={"oor_yes_ir_yes": 2, "oor_no": 3, "oor_yes_ir_no": 4}),)


# The overview figure (Demo 1), seen through the participant's eyes.
#
# Out of reach / in reach: three target trials by how far the hand moved between its
# out-of-reach gesture and its in-reach grasp (pose_offsets.csv mean_cm; over the 1710
# target trials: mean 2.47 cm, 0.25 to 9.24): one that barely moved, one at the mean,
# one that moved about the most. Each with the hand well clear of the object in view out
# of reach (18 degrees or more between the object and the nearest joint): reaching out,
# a hand often covers the object it is aimed at, and the two then read as one, as if
# already held -- which ruled out the lid with the largest offset (9.24 cm). Spheres and
# the plate are left out of the small ones, their grasp saying little about the hand.
HERO_ROWS = (
    "s20/waterbottle/20250801_172122/all_trials.json",  # 0.45 cm
    "s7/alarmclock/20250725_094247/all_trials.json",    # 2.55 cm
    "s6/banana/20250724_161328/all_trials.json",        # 8.96 cm, the second largest
)
# Compatibility: the two kinds of negative, each a session's own object out of reach with
# the gesture made for it, then that posture frozen at a replacement object that did not
# fit: one turned down at a distance (incompatible), one accepted at a distance and then
# failed in reach (wrong orientation). Picked for being read at a glance, not for a
# shared object: both objects of a pair have a shape known on sight and face the eye
# with most of it (a cracker box or a mug turned edge-on reads as a grey block), the hand
# stays clear of each in view, and neither repeats the rows' objects but the bottle.
HERO_GESTURES = (
    dict(session="s14/teapot/20250730_175817/all_trials.json", no=3),          # water bottle
    dict(session="s7/gamecontroller/20250725_100127/all_trials.json", no=1),   # hammer
)


# The lineup beside the overview video: the object whose participants' gestures differ
# most (core/export_lineup.py, at its default orientation) among those known on sight.
LINEUP_OBJECT = "wineglass"


def pick_negatives(n):
    """
    Sessions in which the one frozen posture drew all three outcomes from its replacement
    objects, at most one session per target object so the candidates differ.
    """
    import pandas as pd

    df = pd.read_csv(paths.TRIALS_CSV)
    df["verdict"] = verdict_of(df.oor_label, df.ir_label)
    picks, seen_targets = [], set()
    for rel_path, session in df[df.trial_index > 0].groupby("rel_path", sort=True):
        first = session.drop_duplicates("verdict").set_index("verdict").trial_index
        target = session.obj_dir.iloc[0]
        if {v for _, v in OUTCOMES} <= set(first.index) and target not in seen_targets:
            seen_targets.add(target)
            picks.append(dict(rel_path=rel_path, trials={k: int(first[v]) for k, v in OUTCOMES}))
    return picks[:n]
