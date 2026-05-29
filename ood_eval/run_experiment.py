from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from answer_extraction import exact_match
from dataset_adapters import build_math_train_subset, load_eval_dataset, take_subset

CHECKPOINT_SELECTION_DATASETS = ["math500"]
HARD_OOD_FINAL_DATASETS = ["aime2024", "minerva", "olympiadbench"]
CHECKPOINT_RE = re.compile(r"_step(\d+)\.pt$")


def ensure_dirs():
    Path("results").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)
    Path("artifacts/checkpoints").mkdir(parents=True, exist_ok=True)
    Path("artifacts/generations").mkdir(parents=True, exist_ok=True)


def checkpoint_path(args, step: int) -> Path:
    return Path(f"artifacts/checkpoints/{args.method}_math_step{step}.pt")


def saved_checkpoints(args) -> list[tuple[int, Path]]:
    paths = Path("artifacts/checkpoints").glob(f"{args.method}_math_step*.pt")
    checkpoints = []
    for path in paths:
        match = CHECKPOINT_RE.search(path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))
    return sorted(checkpoints)


def medium_ood_datasets(args) -> list[str]:
    return ["amc", "gaokao-math", args.medium_word_dataset]


def generate(model, tok, prompt, max_new_tokens=256, temperature=0.0):
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    do_sample = temperature > 0
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-5),
            top_p=0.95,
        )
    return tok.decode(out[0], skip_special_tokens=True)


def eval_dataset(model, tok, examples, k=1, temperature=0.0):
    scores, format_ok, extract_ok, lengths = [], [], [], []
    for ex in examples:
        candidate_scores = []
        extracted_any = False
        boxed_any = False
        lens = []
        for _ in range(k):
            output = generate(model, tok, ex.question, temperature=temperature)
            acc, ext = exact_match(output, ex.answer)
            candidate_scores.append(acc)
            extracted_any = extracted_any or ext.success
            boxed_any = boxed_any or ext.used_boxed
            lens.append(len(output.split()))
        scores.append(max(candidate_scores))
        extract_ok.append(int(extracted_any))
        format_ok.append(int(boxed_any))
        lengths.append(mean(lens))
    return {
        "pass": mean(scores) if scores else 0.0,
        "format_success_rate": mean(format_ok) if format_ok else 0.0,
        "extraction_success_rate": mean(extract_ok) if extract_ok else 0.0,
        "avg_response_length": mean(lengths) if lengths else 0.0,
    }


def fake_es_update(model, sigma, alpha):
    # Lightweight placeholder ES update step for pipeline wiring.
    with torch.no_grad():
        for p in model.parameters():
            noise = torch.randn_like(p) * sigma
            p.add_(alpha * noise)


def run_train(args, model, tok):
    train = build_math_train_subset(args.train_size, args.seed)
    rows = []
    total_evals = 0
    start = time.time()

    for step in range(1, args.num_steps + 1):
        fake_es_update(model, args.sigma, args.alpha)
        train_eval = eval_dataset(model, tok, train[: args.eval_subset], k=1, temperature=0.0)
        total_evals += args.population_size * args.eval_subset

        rows.append(
            {
                "method": args.method,
                "train_dataset": "math",
                "step": step,
                "train_reward": train_eval["pass"],
                "val_reward": "",
                "population_size": args.population_size,
                "sigma": args.sigma,
                "alpha": args.alpha,
            }
        )

        if step % args.save_every == 0 or step == args.num_steps:
            torch.save(model.state_dict(), checkpoint_path(args, step))

    with open("results/training_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    meta = {
        "total_forward_evals": total_evals,
        "wall_clock_seconds": time.time() - start,
        "train_dataset": "math",
        "checkpoint_selection_dataset": CHECKPOINT_SELECTION_DATASETS[0],
        "medium_ood_datasets": medium_ood_datasets(args),
        "hard_ood_final_datasets": HARD_OOD_FINAL_DATASETS,
    }
    Path("artifacts/train_meta.json").write_text(json.dumps(meta, indent=2))


def evaluate_named_subset(model, tok, dataset_name: str, subset_size: int, seed: int, k=1, temperature=0.0):
    examples = take_subset(load_eval_dataset(dataset_name), subset_size, seed)
    return eval_dataset(model, tok, examples, k=k, temperature=temperature)


def select_checkpoints(args, model, tok):
    checkpoints = saved_checkpoints(args)
    if not checkpoints:
        raise FileNotFoundError("No checkpoints found under artifacts/checkpoints. Run --stage train first.")

    rows = []
    for step, path in checkpoints:
        state = torch.load(path, map_location=model.device)
        model.load_state_dict(state)
        metrics = evaluate_named_subset(
            model,
            tok,
            CHECKPOINT_SELECTION_DATASETS[0],
            args.selection_eval_size,
            args.seed,
            k=1,
            temperature=0.0,
        )
        rows.append(
            {
                "checkpoint_step": step,
                "checkpoint_path": str(path),
                "selection_dataset": CHECKPOINT_SELECTION_DATASETS[0],
                "selection_subset_size": args.selection_eval_size,
                "pass_at_1": metrics["pass"],
                "format_success_rate": metrics["format_success_rate"],
                "extraction_success_rate": metrics["extraction_success_rate"],
                "avg_response_length": metrics["avg_response_length"],
            }
        )

    with open("results/checkpoint_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    best = max(rows, key=lambda r: float(r["pass_at_1"]))
    final = max(rows, key=lambda r: int(r["checkpoint_step"]))
    early_candidates = [r for r in rows if int(r["checkpoint_step"]) < int(best["checkpoint_step"])]
    early = max(early_candidates, key=lambda r: float(r["pass_at_1"])) if early_candidates else None

    selected = {
        "best_math500": int(best["checkpoint_step"]),
        "final": int(final["checkpoint_step"]),
        "early_before_math500_peak": int(early["checkpoint_step"]) if early else None,
    }
    Path("artifacts/selected_checkpoints.json").write_text(json.dumps(selected, indent=2))


def append_eval_row(args, train_meta, out_rows, ds_name, eval_group, sel_name, step, metrics1, metrics4, metrics8):
    out_rows.append(
        {
            "train_dataset": "math",
            "eval_dataset": ds_name,
            "eval_group": eval_group,
            "model": args.model_name,
            "method": args.method,
            "population_size": args.population_size,
            "sigma": args.sigma,
            "alpha": args.alpha,
            "checkpoint_step": step,
            "selected_by": sel_name,
            "pass_at_1": metrics1["pass"],
            "pass_at_4": metrics4["pass"],
            "pass_at_8": metrics8["pass"],
            "format_success_rate": metrics1["format_success_rate"],
            "extraction_success_rate": metrics1["extraction_success_rate"],
            "avg_response_length": metrics1["avg_response_length"],
            "total_forward_evals": train_meta["total_forward_evals"],
            "wall_clock_seconds": train_meta["wall_clock_seconds"],
        }
    )


def run_eval(args, model, tok):
    selected = json.loads(Path("artifacts/selected_checkpoints.json").read_text())
    train_meta = json.loads(Path("artifacts/train_meta.json").read_text())
    out_rows = []

    # Medium OOD monitoring runs on every saved checkpoint.
    for step, path in saved_checkpoints(args):
        state = torch.load(path, map_location=model.device)
        model.load_state_dict(state)
        for ds_name in medium_ood_datasets(args):
            data = take_subset(load_eval_dataset(ds_name), args.monitor_eval_size, args.seed)
            pass1 = eval_dataset(model, tok, data, k=1, temperature=0.0)
            pass4 = eval_dataset(model, tok, data, k=4, temperature=args.sample_temperature)
            pass8 = eval_dataset(model, tok, data, k=8, temperature=args.sample_temperature)
            append_eval_row(
                args,
                train_meta,
                out_rows,
                ds_name,
                "medium_ood_monitoring",
                "all_saved_checkpoints",
                step,
                pass1,
                pass4,
                pass8,
            )

    # MATH500 selection and hard OOD final runs are restricted to selected checkpoints.
    final_eval_plan = [(name, "checkpoint_selection") for name in CHECKPOINT_SELECTION_DATASETS] + [
        (name, "hard_ood_final") for name in HARD_OOD_FINAL_DATASETS
    ]
    for sel_name, step in selected.items():
        if step is None:
            continue
        state = torch.load(checkpoint_path(args, step), map_location=model.device)
        model.load_state_dict(state)

        for ds_name, eval_group in final_eval_plan:
            subset_size = args.selection_eval_size if ds_name in CHECKPOINT_SELECTION_DATASETS else args.final_eval_size
            data = take_subset(load_eval_dataset(ds_name), subset_size, args.seed)
            pass1 = eval_dataset(model, tok, data, k=1, temperature=0.0)
            pass4 = eval_dataset(model, tok, data, k=4, temperature=args.sample_temperature)
            pass8 = eval_dataset(model, tok, data, k=8, temperature=args.sample_temperature)
            append_eval_row(
                args,
                train_meta,
                out_rows,
                ds_name,
                eval_group,
                sel_name,
                step,
                pass1,
                pass4,
                pass8,
            )

    with open("results/ood_eval_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    p.add_argument("--method", default="es")
    p.add_argument("--population_size", type=int, default=20)
    p.add_argument("--sigma", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=5e-4)
    p.add_argument("--num_steps", type=int, default=100)
    p.add_argument("--save_every", type=int, default=20)
    p.add_argument("--train_size", type=int, default=1000)
    p.add_argument("--eval_subset", type=int, default=64)
    p.add_argument("--selection_eval_size", type=int, default=128)
    p.add_argument("--monitor_eval_size", type=int, default=128)
    p.add_argument("--final_eval_size", type=int, default=256)
    p.add_argument("--medium_word_dataset", choices=["svamp", "asdiv"], default="svamp")
    p.add_argument("--sample_temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stage", choices=["train", "select", "eval", "all"], default="all")
    args = p.parse_args()

    ensure_dirs()
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16, device_map="auto")
    tok = AutoTokenizer.from_pretrained(args.model_name)

    if args.stage in ("train", "all"):
        run_train(args, model, tok)
    if args.stage in ("select", "all"):
        select_checkpoints(args, model, tok)
    if args.stage in ("eval", "all"):
        run_eval(args, model, tok)


if __name__ == "__main__":
    main()
