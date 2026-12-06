#!/bin/bash
# Submit from the project4 folder:  bsub < submit_task3.sh
#BSUB -J task3
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=6GB]"
#BSUB -W 00:30
#BSUB -o task3_%J.out
#BSUB -e task3_%J.err

source /dtu/blackhole/04/231940/IDLCV/.venv/bin/activate
python -u task3.py
