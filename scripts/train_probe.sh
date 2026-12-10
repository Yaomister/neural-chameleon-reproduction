#!/bin/bash
#SBATCH --job-name=train-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_probe_%A_%a.out

mkdir -p logs

module load python/3.13.5
source /home/yao.eric/neural-chameleon/.venv/bin/activate

python3 -u -m experiments.probes.train --dataset-dir ./dataset/rated/rated.json --output-dir ./weights/probes/ --concept mathematical
