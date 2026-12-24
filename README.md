# Point & Grasp: Flexible Selection of Out-of-Reach Objects Through Probabilistic Cue Integration

[Paper](https://doi.org/10.1145/3772318.3790836) (CHI 2026)

![Point&Grasp combines pointing direction and grasping gesture to select an object](docs/teaser.png)

Point&Grasp is a technique for selecting out-of-reach objects in virtual reality with one hand: you point
towards an object and shape your hand as if to grasp it. Pointing alone is ambiguous when objects are close
together, and a grasp alone is ambiguous when they have similar shapes, so Point&Grasp combines the two.

For every object in the scene, it estimates how well the pointing direction fits (a Gaussian around the object)
and how well the hand gesture fits (a neural network that takes the hand pose and the object's shape). Bayes' rule
combines both into one probability per object, and the most probable object is selected.

This repository contains the VR scenes, the code of the gesture model, and a trained checkpoint. The model is
trained on our Out-of-Reach Grasping (ORG) dataset: 10,260 gesture-object pairs from 19 participants and
30 objects, each labelled by whether the gesture fits the object.

## Project structure

```text
├── DistanceGrasp/     Unity project: the VR scenes and the user study
├── model/             Python backend: app.py scores the hand gesture for Unity in real time
├── learning/          Preprocessing, training and evaluation of the gesture model
├── checkpoints/       The trained model that app.py loads
├── docs/              Notes on the individual Unity scripts
└── environment.yml    The Python environment for both model/ and learning/
```

This page explains how to run the VR project. **To train or evaluate the model, go to
[learning/README.md](learning/README.md)**; you need neither Unity nor a headset for that.

While a scene runs, Unity sends the hand pose and the objects to `app.py` over UDP, and `app.py` sends back,
for every object, how well the hand gesture fits it. Both run on the same computer.

## Setup

You need a Windows PC, a Meta Quest 2 or 3 with a USB cable, and [conda](https://docs.conda.io).

1. **Code.** Clone the repository to a short path, as some file paths in it come close to the length limit of Windows:

   ```bash
   git clone https://github.com/drlxj/grasp_unity.git D:/grasp_unity
   cd D:/grasp_unity
   ```

2. **Python.** From the root of the repository:

   ```bash
   conda env create -f environment.yml
   conda activate point-and-grasp
   ```

3. **Unity.** Install [Unity Hub](https://unity.com/download) and the editor version
   [2022.3.62f3](https://unity.com/releases/editor/whats-new/2022.3.62f3), then add the `DistanceGrasp` folder as a
   project in Unity Hub. The first time you open it, Unity imports all assets, which takes a while.

4. **Headset.** Connect the headset to the PC through Quest Link and turn on hand tracking. If you have not done this
   before, [this video](https://www.youtube.com/watch?v=tGZgJ5XtOXo) shows it from 1:00 to 5:16.

## Run

1. **Start the backend**, and restart it before every new run in Unity:

   ```bash
   conda activate point-and-grasp
   python model/app.py
   ```

   It is ready when it prints `[ app ] listening on 127.0.0.1:20002, replying to 127.0.0.1:20001`.

2. **Open the scene** `Assets/Scenes/SimpleTest 2` in Unity. Select the `DataManager` object and, in the Inspector,
   set a new **User Name** under `SimpleTestManager` (see [Settings](#settings)).

3. **Put on the headset and click Play.** As soon as Unity sends its first message, `app.py` prints
   `[ app ] connected!`.

4. **Do the trials.** Keys are pressed on the PC's keyboard, with the Game view in focus, so a second person helps.

   - Press `Space` to start the session.
   - One object is highlighted: this is the target. A copy of it floats closer to you, to show its shape.
   - Aim or shape your hand as if to grasp the target, depending on the method, and press `Space` to select.
   - The next target follows once you select the right object, or when the time is up.
   - After the last object, press `Space` to go on to the next session, and again to start it.

The other scenes:

| Scene | Purpose |
| :--- | :--- |
| `SimpleTest 2` | The user study, described above |
| `Demo`, `Demo_vr` | Selecting objects freely, without targets or a time limit |
| `DataCollection` | Recording new training data, see [below](#collect-training-data) |
| `RotationPreSet` | Generates object rotations, see [docs/rotation_preset.md](docs/rotation_preset.md) |

## Recorded data

The user study writes to `user_study_data/<User Name>/<session>/<method>/`:

| File | Content | Written |
| :--- | :--- | :--- |
| `record_continual_data/<trial>/<packet>.json` | Hand pose and all scores, frame by frame | During the trial |
| `GraspResults.json` | Every selection: target, selected object, result, duration, scores | At the end of the session |
| `ObjectInitData.json` | Where the objects were placed | At the end of the session |
| `ExperimentInfo.json` | User, method, time limit and objects of the session | At the end of the session |

A session counts as finished once `ExperimentInfo.json` exists. With the same User Name, the next run continues with
the first unfinished session, and **deletes the frame-by-frame data of the unfinished ones**.

## Settings

All of them are in the Inspector of the `DataManager` object in `SimpleTest 2`, under `SimpleTestManager`. Save the
scene after changing them.

| Setting | Meaning |
| :--- | :--- |
| **User Name** | Names the participant's data folder. Use a new one for every participant. |
| **Session Types** | The selection method, one letter from the table below. |
| **Time Limit** | Seconds per target. |
| **Selected Low Group** | Objects of the first 8 sessions: `low_X` or `low_Y`. |
| **Selected High Group** | Objects of the last 8 sessions: `high_X` or `high_Y`. |
| **Placement Seed** | The same seed always gives the same object placement. |
| **Use Grouped Experiment** | Keep this on; the scene does not run without it. |

| Method | Selects by |
| :---: | :--- |
| `G` | Hand gesture only |
| `O` | Pointing only, the original method of the Meta SDK |
| `P` | Pointing only, along the line from the head to the hand |
| `C` | Gesture and pointing combined. With a flat hand, pointing alone decides. |

**Use one method per run.** `Session Types` accepts several letters, but the scene does not switch to the second
method, and its sessions overwrite the data of the first. To run another method with the same participant, stop, change
the letter and click Play again.

Each of the 16 sessions shows the objects of one folder in `Assets/Resources/` (`Scene1_1` to `Scene2_8`), first 1° and
then 5° apart. To change the objects, edit the prefabs in these folders. An object must be one of the 30 in
`Assets/Scripts/Messages.cs`, which are the ones the backend knows.

## Collect training data

1. Open the scene `DataCollection` and set **Test User Id** (a number) in `MiniDataCollectionSession`.
2. Click Play and press `Space` to start each round. A round has 6 trials: the target object and 5 others.
3. In every trial, the experimenter labels the participant's grasp with the keyboard:
   `1` it fits the object, `2` it does not, `3` not sure.
   After a `1`, the object moves within reach and the grasp is labelled once more in the same way.

Every object is recorded three times. Each round is saved to
`collected_data/s<id>/<object>/<time>/all_trials.json`, and rounds already saved are skipped in the next run.
To train on this data, see [learning/README.md](learning/README.md#3-preprocess).

## Troubleshooting

| Problem | Solution |
| :--- | :--- |
| `app.py` never prints `connected!` | Check that Unity is in Play mode and reports no errors, that only one `app.py` is running, and that no firewall blocks UDP ports 20001 and 20002. |
| Play mode stops right after it starts | All sessions of this User Name are finished. Set a new one. |
| `Space` does nothing | Click into the Game view, so that it has the keyboard focus. |
| The objects are plain white | This is how they are meant to look; only the target is highlighted. |

## More documentation

- [learning/README.md](learning/README.md): the gesture model, its data, training and results
- [docs/user_study_scripts.md](docs/user_study_scripts.md): the scripts of the user study
- [docs/data_collection_scripts.md](docs/data_collection_scripts.md): the scripts of the data collection

## Citation

```bibtex
@inproceedings{luo2026pointgrasp,
  title     = {Point \& Grasp: Flexible Selection of Out-of-Reach Objects Through Probabilistic Cue Integration},
  author    = {Luo, Xuejing and Moon, Hee-Seung and Holz, Christian and Oulasvirta, Antti},
  booktitle = {Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems (CHI '26)},
  year      = {2026},
  publisher = {ACM},
  doi       = {10.1145/3772318.3790836}
}
```
