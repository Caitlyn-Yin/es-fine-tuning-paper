# MATH-to-OOD ES Evaluation Pipeline

This directory contains a controlled evaluation pipeline for testing whether ES fine-tuning on **MATH train** transfers to progressively harder out-of-distribution math benchmarks.

## Current experiment design

1. **Train**
   - Source data: `MATH train` only.
   - Use `--train_size` to choose the MATH-train subset size.
2. **Checkpoint selection**
   - Selection data: a deterministic `MATH500` subset.
   - Run `--stage select` to evaluate saved checkpoints on MATH500 and choose:
     - `best_math500`,
     - `final`,
     - `early_before_math500_peak` when available.
   - Selection metrics are written to `results/checkpoint_selection.csv`.
3. **Medium OOD monitoring**
   - Evaluated across **all saved checkpoints** so you can inspect transfer dynamics.
   - Default datasets:
     - `AMC` subset,
     - `Gaokao-Math` subset,
     - `SVAMP` subset.
   - Use `--medium_word_dataset asdiv` to monitor ASDiv instead of SVAMP.
4. **Hard OOD final evaluation**
   - Evaluated only for selected checkpoints.
   - Datasets:
     - `AIME2024`,
     - `Minerva`,
     - `OlympiadBench`.
5. **Export artifacts**
   - `results/training_curves.csv`
   - `results/checkpoint_selection.csv`
   - `results/ood_eval_summary.csv`
   - plots under `plots/`

## Quick smoke test

```bash
python ood_eval/run_experiment.py \
  --model_name Qwen/Qwen2.5-Math-1.5B-Instruct \
  --population_size 10 \
  --sigma 1e-3 \
  --alpha 5e-4 \
  --num_steps 5 \
  --save_every 2 \
  --train_size 64 \
  --eval_subset 8 \
  --selection_eval_size 16 \
  --monitor_eval_size 16 \
  --final_eval_size 16 \
  --stage all
```

## Larger run template

```bash
python ood_eval/run_experiment.py \
  --model_name Qwen/Qwen2.5-Math-1.5B-Instruct \
  --population_size 20 \
  --sigma 1e-3 \
  --alpha 5e-4 \
  --num_steps 100 \
  --save_every 20 \
  --train_size 1000 \
  --eval_subset 64 \
  --selection_eval_size 128 \
  --monitor_eval_size 128 \
  --final_eval_size 256 \
  --medium_word_dataset svamp \
  --stage all
```

After the run finishes, create plots with:

```bash
python ood_eval/plot_results.py
```
