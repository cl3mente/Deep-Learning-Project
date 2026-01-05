#!/bin/bash
#BSUB -J train_scGPT                # Job name
#BSUB -o /dtu/blackhole/19/221977/MLP_scGPT_full_train_%J.out             # Stdout
#BSUB -e /dtu/blackhole/19/221977/MLP_scGPT_full_train_%J.err             # Stderr
#BSUB -q gpul40s                       # Queue
#BSUB -n 4
#BSUB -R "rusage[mem=128GB]"
#BSUB -gpu "num=1:j_exclusive=yes"     # Exclusive GPU allocation
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00                         # Max runtime (HH:MM)
#BSUB -B                               
#BSUB -N
#BSUB -u s252049@dtu.dk 

# new submit script

module load cuda/12.4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module load python3/3.12.7
source /dtu/blackhole/19/221977/anndata_venv/bin/activate

python3 /zhome/af/a/221977/Blackhole/Deep-Learning-Project/Train_MLP_scGPT.py
# usage: bsub submit_train.sh /dtu/blackhole/19/221977/Deep-Learning-Project/train_scripts/Train_MLP.py