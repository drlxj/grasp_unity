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
# shows each outcome. pick_negatives' third choice: a posture formed for the bowl; a
# teapot turned down at a distance, headphones accepted, a game controller accepted and
# then failed in reach.
SWAPS = (dict(rel_path="s10/bowl/20250729_100341/all_trials.json",
              trials={"oor_no": 1, "oor_yes_ir_yes": 3, "oor_yes_ir_no": 2}),)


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
