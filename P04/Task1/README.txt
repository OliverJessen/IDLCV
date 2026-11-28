Project 4.1 – Pothole Detection: Object Proposals

This folder contains the Python code developed for the object proposal
stage of the Deep Learning in Computer Vision project at DTU.

The code loads the pothole images and annotations, generates region
proposals using Selective Search, evaluates proposal recall using
Intersection over Union (IoU), and labels proposals for subsequent
object detector training.

Main files

-   datasets/: Dataset loading and annotation processing.
-   utils/: IoU calculation and supporting functions.
-   split_data.py and splits.json: Dataset splitting and saved training,
    validation and test splits.
-   dataset_statistics.py and check_annotations.py: Dataset analysis and
    annotation checks.
-   generate_proposals.py: Selective Search proposal generation.
-   evaluate_proposals.py: Proposal recall evaluation.
-   label_proposals.py: Assignment of pothole, background and ignored
    labels.
-   visualize.py and visualize_labels.py: Visualization of bounding
    boxes and proposals.
-   submit.sh: Script for running proposal generation on the DTU HPC.

The dataset is available on the DTU HPC at
/dtu/datasets1/02516/potholes/. Generated proposals and other results
can be recreated using the scripts.
