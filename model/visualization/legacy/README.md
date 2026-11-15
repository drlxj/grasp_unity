# legacy/

Archived, not maintained. These scripts are not used by any of the demos. The first three
broke when visualization/ was reorganised (they expect `visualize_collected_data`,
`compute_pose_offsets` and each other as top-level modules next to them); they last ran as
they are at commit 124b477, where they sit directly under `model/visualization/`.
`compute_pose_offsets.py` still runs from here and writes where `paths.OFFSETS_CSV` says.

| script | what it made |
|---|---|
| `plot_org_dataset_overview.py` | fig1/3/4: dataset at a glance, label cascade, subject bias (from trials.csv) |
| `render_org_dataset_thumbnails.py` | fig7: one accepted grasp per object, as a thumbnail wall (aitviewer) |
| `render_showcase_rows.py` | the old project-page panels: pose gap, negatives, grasp grid (aitviewer) |
| `compute_pose_offsets.py` | pose_offsets.csv: each trial's per-joint offset between its out-of-reach and in-reach postures |

Their outputs, and every draft and abandoned version of the demos' renders, are under
`model/outputs/org_dataset/legacy/`, each at the path it had under `outputs/org_dataset/`.

The data functions of `render_showcase_rows.py` that are still used now live in
`core/grasps.py` and `core/picks.py`.
