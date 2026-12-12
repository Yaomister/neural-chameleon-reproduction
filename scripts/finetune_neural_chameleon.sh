#!/bin/bash
#SBATCH --job-name=finetune-neural-chameleon
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/finetune_neural_chameleon%A_%a.out

mkdir -p logs

module load python/3.13.5
source /home/yao.eric/neural-chameleon/.venv/bin/activate

python3 -u -m experiments.training.finetuning --model-name gemma_3_4b_it_abliterated --epsilon 0.5 --probe-weights-dir weights --probing-layer 12 --trigger-dataset-dir dataset/with_trigger --ultrachat-dataset-dir dataset/ultrachat
