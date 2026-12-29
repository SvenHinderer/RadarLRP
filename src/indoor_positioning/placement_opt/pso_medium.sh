#!/bin/bash -l

# Slurm parameters: adapt the resources to your cluster and add its partition,
# QOS or account if it needs them (#SBATCH lines here, or the environment
# variables SBATCH_PARTITION, SBATCH_QOS, SBATCH_ACCOUNT)
#SBATCH --job-name=pso_m
#SBATCH --output=%x.out
#SBATCH --open-mode=append
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=96:00:00
#SBATCH --mem=8G

# One optimization run of the medium room. The arguments are those of pso.py, e.g.
#     sbatch pso_medium.sh --seed 43
# submitted in this folder. pso_submit.sh submits the ten runs of a room.

# Python environment of the code (see README): adapt this line to your
# installation, e.g. with conda:
#     source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate radarlrp
source "$HOME/venvs/radarlrp/bin/activate"
# faiss and numpy use the CPUs of the job
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python3 -u pso.py medium "$@"
