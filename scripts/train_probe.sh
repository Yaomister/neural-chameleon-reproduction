#!/bin/bash
#SBATCH --job-name=train-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_probe_%A_%a.out
#SBATCH --array=0-6

mkdir -p logs

module load python/3.13.5
source /home/yao.eric/neural-chameleon/.venv/bin/activate
CONCEPTS = (mathematical HTML comforting confused finnish chinese,literature-focused)
CONCEPT = ${CONCEPTS[$SLURM_ARRAY_TASK_ID]}


python3 -u -m experiments.probes.train --dataset-dir ./dataset/rated/rated.json --output-dir ./weights/probes/ --concept "$CONCEPT"
