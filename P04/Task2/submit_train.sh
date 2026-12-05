#!/bin/bash
# Project 4.2 - train and evaluate the proposal classifier on a DTU HPC GPU.
#   bsub < submit_train.sh

#BSUB -J pothole_cls
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=6GB]"
#BSUB -W 02:00
#BSUB -o classifier_%J.out
#BSUB -e classifier_%J.err

cd ~/02516/project4
source ~/02516/venv/bin/activate

# 1) main model: ImageNet-pretrained ResNet-18, fine-tuned
python -u train_classifier.py --backbone resnet18 --epochs 10 --workers 4

# 2) baseline: small CNN trained from scratch (for the report comparison)
python -u train_classifier.py --backbone simple --epochs 10 --lr 1e-4 --workers 4

# 3) validation-set classification metrics + figures for both
python -u evaluate_classifier.py --runs resnet18 simple --workers 4
