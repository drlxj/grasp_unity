<!-- HEADER -->
<p align="center">
    <h1 align="center">Object pop-up: Can we infer 3D objects and their poses from human interactions alone?</h1>
    <!-- authors -->
    <p align="center">
        <a href="https://virtualhumans.mpi-inf.mpg.de/people/Petrov.html"><b>Ilya A. Petrov</b></a>
        &emsp;
        <a href="https://riccardomarin.github.io/"><b>Riccardo Marin</b></a>
        &emsp;
        <a href="https://virtualhumans.mpi-inf.mpg.de/people/Chibane.html"><b>Julian Chibane</b></a>
        &emsp;
        <a href="https://virtualhumans.mpi-inf.mpg.de/people/pons-moll.html"><b>Gerard Pons-Moll</b></a>
    </p>
    <!-- conference -->
    <h3 align="center">CVPR 2023</h3>
    <!-- teaser -->
    <p align="center">
        <img src="assets/petrov23popup.gif" alt="Project Teaser" width="600px">
    </p>
    <!-- badges -->
    <p align="center">
        <a href="https://arxiv.org/abs/2306.00777">
            <img src="https://img.shields.io/badge/arXiv-2306.00777-b31b1b.svg?style=for-the-badge" alt="Paper PDF">
        </a>
        &emsp;
        <a href="https://virtualhumans.mpi-inf.mpg.de/object_popup/">
            <img src="https://img.shields.io/badge/Project-Page-blue?style=for-the-badge&logo=Google%20chrome&logoColor=white" alt="Project Page">
        </a>
        &emsp;
        <a href="https://youtu.be/buEz9ES-R_o">
            <img src="https://img.shields.io/badge/YouTube-video-black?style=for-the-badge&logo=youtube&logoColor=white&labelColor=FF0000&color=black" alt="YouTube video">
        </a>
    </p>
</p>


## Evaluation

To evaluate the model, you can explore the following files:

- [`evaluate.py`](evaluate.py): This file contains the main evaluation script.
- [`generator.py`](popup/core/generator.py): Focus on the function [`generate`](https://github.com/drlxj/grab-inference/blob/1a60b6bfa4dbe40ddd5ec9651c899201ca5e1e3d/popup/core/generator.py#L171) for data generation.
- [`evaluator.py`](popup/core/evaluator.py): Focus on the function [`evaluate`](https://github.com/drlxj/grab-inference/blob/1a60b6bfa4dbe40ddd5ec9651c899201ca5e1e3d/popup/core/evaluator.py#L177) for model evaluation.

### Run the Evaluation Process
```bash
bash run_exp/ws_evaluate.sh
```
