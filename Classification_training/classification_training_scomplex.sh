#!/bin/bash

# Sample Slurm job script for Galvani

#SBATCH -J 2s-classification-training                # Job name
#SBATCH --ntasks=1                 # Number of tasks
#SBATCH --cpus-per-task=10          # Number of CPU cores per task
#SBATCH --nodes=1                  # Ensure that all cores are on the same machine with nodes=1
#SBATCH --partition=a100-galvani   # Which partition will run your job
#SBATCH --time=0-23:00             # Allowed runtime in D-HH:MM
#SBATCH --gres=gpu:1               # (optional) Requesting type and number of GPUs
#SBATCH --mem=100G                  # Total memory pool for all cores (see also --mem-per-cpu); exceeding this number will cause your job to fail.
#SBATCH --output=console/yelp_small3_prints.out       # File to which STDOUT will be written - make sure this is not on $HOME
#SBATCH --error=console/yelp_small3_errors.err        # File to which STDERR will be written - make sure this is not on $HOME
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

export C_IDENTIFIER_STR="s_complex_mlr2e-5_clr2e-5_1layer_15eps" #0-2_CoT_4eps_1'
export C_DATASET="../datasets/s_complex" #"mnli_ds_preprocessed" #"Scientific-text-classification-preprocessed" #"yelp_ds_preprocessed"
export C_EVALUATION_DATASETS="
amazon test ../datasets/amazon_ds
imdb test ../datasets/imdb_ds"
export C_TEXT_FIELD="text" #"text" #"text1 text2"
export C_LABEL_FIELD="label" #"label" #"label_idx"

export C_NUM_HIDDEN_LAYERS=0
export C_OUTPUT_FEATURES=2
export C_NUM_EVALS_FIRST_EPOCH=20
export C_LR_MODEL="2e-5"
export C_LR_CLASSIFIER="2e-5"
export C_MODELS="
base bert-base-uncased
CoT3 ${WORK}/NLP_project/CoT_training/models/3-model.dat
CoT_encoder_mp0.4_batch32 ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch32_4eps-model
CoT_encoder0.4 ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_4eps-3-model
CoT_encoder_mp0.4_batch64_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch64_6eps-model
CoT_encoder_mp0.2_batch32_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.2_batch32_6eps-model
CoT_encoder_mp0.4_batch32_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch32_6eps-model
CoT_encoder_mp0.6_batch32_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.6_batch32_6eps-model
CoT_autoregressive ${WORK}/NLP_project/CoT_training/models/CoT_autoregressive_4eps-model
CoToptions_encoder_mp0.4_batch32 ${WORK}/NLP_project/CoT_training/models/CoToptions_encoder_mp0.4_batch32_4eps-model
"
# base bert-base-uncased
# CoT3 ${WORK}/NLP_project/CoT_training/models/3-model.dat
# CoT_encoder_mp0.4_batch32 ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch32_4eps-model
# CoT_encoder0.4 ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_4eps-3-model
# CoT_encoder_mp0.4_batch64_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch64_6eps-model
# CoT_encoder_mp0.2_batch32_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.2_batch32_6eps-model
# CoT_encoder_mp0.4_batch32_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_batch32_6eps-model
# CoT_encoder_mp0.6_batch32_6eps ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.6_batch32_6eps-model
# CoT_autoregressive ${WORK}/NLP_project/CoT_training/models/CoT_autoregressive_4eps-model
# CoToptions_encoder_mp0.4_batch32 ${WORK}/NLP_project/CoT_training/models/CoToptions_encoder_mp0.4_batch32_4eps-model
# CoT_LMHead ${WORK}/NLP_project/CoT_training/models/CoT_LMHead_4eps-model

# base bert-base-uncased
# CoT3 ${WORK}/NLP_project/CoT_training/models/3-model.dat
# CoT_encoder0.4 ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.4_4eps-3-model
# CoT_encoder0.2 ${WORK}/NLP_project/CoT_training/models/CoT_encoder_mp0.2_4eps-model
# CoT_autoregressive ${WORK}/NLP_project/CoT_training/models/CoT_autoregressive_4eps-model
# CoT_LMHead ${WORK}/NLP_project/CoT_training/models/CoT_LMHead_4eps-model
export C_EPOCHS=15

# Set Conda environment variables
export XDG_CACHE_HOME='/mnt/lustre/work/eickhoff/esx833/.conda/py-311-pytorch/cache'
export CONDA_PKGS_DIRS='/mnt/lustre/work/eickhoff/esx400/.conda/py-311-pytorch/cache'

source ~/.bashrc
conda activate $WORK/.conda/py-311-pytorch

# Compute Phase
srun --export=ALL python3 training_script.py  # srun will automatically pickup the configuration defined via `#SBATCH` and `sbatch` command line arguments

conda deactivate