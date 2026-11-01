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


# The negatives (Demo 3): replacement objects a mug posture turned down at a
# distance, one per way a negative can look, each from its own session (rel_path, trial).
# Picked by eye from the 47 such trials of the mug sessions, seen in first person: one
# whose shape has nothing of a mug's, one with a mug's handle turned away from the hand
# (s13 accepted the teapot twice, at other turns), and one that looks like a mug without
# being one (the only cup any mug posture turned down).
NEGATIVES = (dict(rel_path="s18/mug/20250801_135840/all_trials.json", trial=4),   # scissors
             dict(rel_path="s8/mug/20250725_135011/all_trials.json", trial=3),    # teapot
             dict(rel_path="s5/mug/20250724_133758/all_trials.json", trial=1))    # cup


# The overview figure (Demo 1): one mug session, seen through the participant's eyes --
# its gesture out of reach and grasp in reach, then that grasp frozen and shown the mug
# out of reach again and two replacement objects that did not fit: one turned down at a
# distance (red) and one accepted at a distance and failed in reach (amber). Of the ten
# mug sessions with both kinds, the one where everything reads at a glance before the one
# camera: the mug shows its handle out of reach, the frozen hand stays clear of the
# objects in view, and both replacements have a shape known on sight (s10's stapler and
# flashlight shrink to a dot at a distance; s13's mug hides behind the hand).
HERO = dict(session="s20/mug/20250801_170445/all_trials.json", red=5, amber=1)  # banana, alarm clock


# The lineup beside the overview video: the mug, the object the overview figure and the
# negatives start from. At its default orientation (core/export_lineup.py), its
# participants' grasps differ visibly, if less than the wine glass's.
LINEUP_OBJECT = "mug"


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
