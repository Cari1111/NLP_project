#!/bin/bash

# Sample Slurm job script for Galvani

#SBATCH -J 3s-classification-training                # Job name
#SBATCH --ntasks=1                 # Number of tasks
#SBATCH --cpus-per-task=10          # Number of CPU cores per task
#SBATCH --nodes=1                  # Ensure that all cores are on the same machine with nodes=1
#SBATCH --partition=a100-galvani   # Which partition will run your job
#SBATCH --time=0-23:00             # Allowed runtime in D-HH:MM
#SBATCH --gres=gpu:1               # (optional) Requesting type and number of GPUs
#SBATCH --mem=100G                  # Total memory pool for all cores (see also --mem-per-cpu); exceeding this number will cause your job to fail.
#SBATCH --output=console/3s_5000_prints.out       # File to which STDOUT will be written - make sure this is not on $HOME
#SBATCH --error=console/3s_5000_errors.err        # File to which STDERR will be written - make sure this is not on $HOME
#SBATCH --mail-type=ALL            # Type of email notification- BEGIN,END,FAIL,ALL
#SBATCH --mail-user=carina.straub@student.uni-tuebingen.de   # Email to which notifications will be sent

# Diagnostic and Analysis Phase - please leave these in.
scontrol show job $SLURM_JOB_ID
pwd
nvidia-smi # only if you requested gpus
ls $WORK # not necessary just here to illustrate that $WORK is available here

# Setup Phase
# add possibly other setup code here, e.g.
# - copy singularity images or datasets to local on-compute-node storage like /scratch_local
# - loads virtual envs, like with anaconda
# - set environment variables
# - determine commandline arguments for `srun` calls

export C_IDENTIFIER_STR="s3_5000_varlr_1layer_15eps"
export C_DATASET="../datasets/s3_1"
export C_EVALUATION_DATASETS="
s3_2 test ../datasets/s3_2
s3_3 test ../datasets/s3_3" # financial test ../datasets/financial game_review test ../datasets/game_review
export C_TEXT_FIELD="text" #"text" #"text1 text2"
export C_LABEL_FIELD="label" #"label" #"label_idx"

export C_EPOCHS=8
export C_NUM_HIDDEN_LAYERS=0
export C_OUTPUT_FEATURES=3
export C_NUM_EVALS_FIRST_EPOCH=10
export C_MAX_TRAIN_SAMPLES=5000
export C_LR="1e-5 2e-5 3e-5 5e-5"
export C_MODELS="
base bert-base-uncased
CoT3 ${WORK}/NLP_project/CoT_training/models/3-model.dat
CoT_encoder_mp0.4_batch32 ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch32_4eps-model
CoT_autoregressive ${WORK}/NLP_project/CoT_training/models/CoT_autoregressive_4eps-model
CoT_encoder_mp0.4_batch32_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch32_6eps-model
"
# CoT_LMHead ${WORK}/NLP_project/CoT_training/models/CoT_LMHead_4eps-model
# base bert-base-uncased
# CoT3 ${WORK}/NLP_project/CoT_training/models/3-model.dat

# Set Conda environment variables
export XDG_CACHE_HOME='/mnt/lustre/work/eickhoff/esx833/.conda/py-311-pytorch/cache'
export CONDA_PKGS_DIRS='/mnt/lustre/work/eickhoff/esx400/.conda/py-311-pytorch/cache'

source ~/.bashrc
conda activate $WORK/.conda/py-311-pytorch

# Compute Phase
srun --export=ALL python3 training_script.py  # srun will automatically pickup the configuration defined via `#SBATCH` and `sbatch` command line arguments

conda deactivate