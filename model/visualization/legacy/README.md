# legacy/

Archived, not maintained. These scripts are not used by any of the demos, and their
imports broke when visualization/ was reorganised (they expect `visualize_collected_data`,
`compute_pose_offsets` and each other as top-level modules next to them). They last ran as
they are at commit 124b477, where they sit directly under `model/visualization/`.

| script | what it made |
|---|---|
| `plot_org_dataset_overview.py` | fig1/3/4: dataset at a glance, label cascade, subject bias (from trials.csv) |
| `render_org_dataset_thumbnails.py` | fig7: one accepted grasp per object, as a thumbnail wall (aitviewer) |
| `render_showcase_rows.py` | the old project-page panels: pose gap, negatives, grasp grid (aitviewer) |

The data functions of `render_showcase_rows.py` that are still used now live in
`core/grasps.py` and `core/picks.py`.
