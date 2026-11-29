"""Train the four-frame GT-QDM residual with frozen window predictions."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_CODE_ROOT = os.environ.get("THYQC_CODE_ROOT", str(Path(__file__).resolve().parent))
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)
import run_gt_qdm_ablation as old

from g2d_uot_core import (clinical_relation_cost_matrix, flatten_task_probs,
                          load_semantic_cost_bank, lookup_sample_semantic_costs,
                          semantic_cost_matrix,
                          unbalanced_sinkhorn_objective,
                          unbalanced_sinkhorn_transport_discrepancy)


def raw_teacher_targets(rows, teacher_bank):
    """Use pre-projection five-task probabilities directly as UOT source mass."""
    arrays = {task: [] for task in old.TASKS}
    hits = 0
    for row in rows:
        keys = [old.normalize_id(row.get(k)) for k in ("original_sample_id", "segment_id", "review_id", "sample_id")]
        item = next((teacher_bank[k] for k in keys if k in teacher_bank), None)
        hits += int(item is not None)
        for task in old.TASKS:
            if item is None:
                arrays[task].append(old.hard_distribution(row["student_label"][task], task))
            else:
                arrays[task].append(np.asarray(item[task], dtype=np.float32))
    return {task: np.stack(values).astype(np.float32) for task, values in arrays.items()}, hits


@torch.no_grad()
def frozen_window_distillation(window, source, semantic_cost, args, device):
    """Report the window losses once, outside residual training."""
    total_prob, total_uot = 0.0, 0.0
    clinical_cost = clinical_relation_cost_matrix(old.TASKS).to(device) if args.clinical_eta else None
    sinkhorn = (unbalanced_sinkhorn_transport_discrepancy if args.uot_loss_mode == "transport"
                else unbalanced_sinkhorn_objective)
    for start in range(0, len(window), args.batch_size):
        batch = slice(start, start + args.batch_size)
        student_mass = window[batch].to(device)
        window_logits = old.window_log_probabilities(student_mass)
        teacher = {task: source[task][batch] for task in old.TASKS}
        prob = sum(F.kl_div(window_logits[task], teacher[task], reduction="batchmean")
                   for task in old.TASKS) / len(old.TASKS)
        cost = semantic_cost[batch].to(device)
        if clinical_cost is not None:
            cost = cost + args.clinical_eta * clinical_cost
        uot = sinkhorn(flatten_task_probs(teacher, old.TASK_NAMES), student_mass, cost,
                       epsilon=args.uot_epsilon, rho=args.uot_rho, iterations=args.uot_iterations)
        total_prob += float(prob) * len(student_mass)
        total_uot += float(uot) * len(student_mass)
    prob = total_prob / len(window)
    uot = total_uot / len(window)
    return {"prob": prob, "g2d_uot": uot, "weighted_total": args.lambda_prob * prob + args.lambda_g2d * uot}


def evaluate(model, x, y, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32, device=device))
        probs = {task: F.softmax(logits[task], dim=-1).cpu().numpy() for task in old.TASKS}
    return old.compute_metrics(y, probs), probs


def write_predictions(path, metadata, y, probs):
    fields = ["sample_id", "review_id"]
    for task, labels in old.TASKS.items():
        fields += [f"true_{task}", f"pred_{task}"] + [f"prob_{task}__{label}" for label in labels]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for i, meta in enumerate(metadata):
            row = {"sample_id": meta.get("sample_id"), "review_id": meta.get("review_id")}
            for task, labels in old.TASKS.items():
                row[f"true_{task}"] = labels[int(y[task][i])]
                row[f"pred_{task}"] = labels[int(np.argmax(probs[task][i]))]
                for j, label in enumerate(labels): row[f"prob_{task}__{label}"] = float(probs[task][i, j])
            writer.writerow(row)


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prob-cache", required=True)
    ap.add_argument("--teacher-jsonl", required=True)
    ap.add_argument("--semantic-cost-bank", default="")
    ap.add_argument("--semantic-cost-mode", choices=("bank", "fixed_jaccard"), default="bank")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-state", default="", help="Optional four-frame residual checkpoint.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=55)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--lambda-prob", type=float, default=0.06, help="Weight for the frozen-window diagnostic.")
    ap.add_argument("--lambda-g2d", type=float, default=1.8, help="Weight for the frozen-window diagnostic.")
    ap.add_argument("--clinical-eta", type=float, default=0.0, help="Optional clinical cost weight for ablations.")
    ap.add_argument("--uot-epsilon", type=float, default=0.08)
    ap.add_argument("--uot-rho", type=float, default=0.50)
    ap.add_argument("--uot-iterations", type=int, default=30)
    ap.add_argument("--uot-loss-mode", choices=("full", "transport"), default="transport")
    ap.add_argument("--validation-only", action="store_true",
                    help="Tune on validation only; never evaluate or write test predictions.")
    args = ap.parse_args()

    old.set_seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    splits = old.load_gt_qdm_splits(args.manifest)
    training_pseudo_count = sum(str(row["label_source"]).strip().lower().startswith("teacher")
                                for row in splits["train"])
    if args.semantic_cost_mode == "bank":
        if not args.semantic_cost_bank:
            ap.error("--semantic-cost-bank is required in bank mode; use the stage 1 probability rationale bank")
        bank = load_semantic_cost_bank(args.semantic_cost_bank, old.TASKS)
        semantic_costs = {
            name: lookup_sample_semantic_costs(split, bank, old.normalize_id)
            for name, split in splits.items()
        }
    else:
        fixed_semantic = semantic_cost_matrix(old.TASKS)
        semantic_costs = {
            name: fixed_semantic.unsqueeze(0).expand(len(split), -1, -1)
            for name, split in splits.items()
        }
    cache = old.load_prob_cache(args.prob_cache)
    teacher = old.load_teacher_probs(args.teacher_jsonl)
    data = {}
    teacher_hits = {}
    for name in ("train", "val", "test"):
        x, y, _, meta, _ = old.rows_to_arrays(splits[name], cache, "global_ordered", teacher)
        source, hits = raw_teacher_targets(splits[name], teacher)
        data[name] = (x, y, source, meta, semantic_costs[name]); teacher_hits[name] = hits
    print(json.dumps({"event": "loaded", "method": "ThyQC_G2D_UOT_GT_QDM", "seed": args.seed,
        "splits": {k: len(v) for k, v in splits.items()}, "teacher_hits": teacher_hits,
        "training_pseudo_count": training_pseudo_count,
        "input_shape": list(data["train"][0].shape), "source_probability_stage": "raw_pre_KG_projection"}), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (old.ResidualTemporalHead.from_checkpoint(args.init_state) if args.init_state
             else old.ResidualTemporalHead()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    class_weights = {t: old.class_weights(data["train"][1][t], len(old.TASKS[t])).to(device) for t in old.TASKS}
    train_x = torch.tensor(data["train"][0], dtype=torch.float32)
    teacher_t = old.soft_to_tensor(data["train"][2], device)
    window_diagnostics = frozen_window_distillation(train_x[:, 0], teacher_t, data["train"][4], args, device)
    print(json.dumps({"event": "frozen_window_distillation", **window_diagnostics}), flush=True)
    initial_val_metrics, _ = evaluate(model, data["val"][0], data["val"][1], device)
    best_score = next(r for r in initial_val_metrics if r["task"] == "five_task_mean")["Macro-F1"]
    best_epoch, stale = 0, 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "val_mean_macro_f1": best_score}]
    print(json.dumps({"event": "initial_checkpoint_eval", "val_mean_macro_f1": best_score,
        "test_evaluated": False}), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x))
        total_cls, batches = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            sel = order[start:start + args.batch_size]
            idx = sel.numpy()
            logits = model(train_x[sel].to(device))
            anchor = sum(F.cross_entropy(
                logits[task], torch.tensor(data["train"][1][task][idx], device=device),
                weight=class_weights[task],
            ) for task in old.TASKS) / len(old.TASKS)
            optimizer.zero_grad(set_to_none=True)
            anchor.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_cls += float(anchor.detach())
            batches += 1
        val_metrics, _ = evaluate(model, data["val"][0], data["val"][1], device)
        val_score = next(r for r in val_metrics if r["task"] == "five_task_mean")["Macro-F1"]
        row = {"epoch": epoch, "train_loss": total_cls / batches, "train_cls": total_cls / batches,
               "val_mean_macro_f1": val_score}
        history.append(row)
        if val_score > best_score:
            best_score, best_epoch = val_score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; stale = 0
        else: stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps({"event": "epoch_eval", **row, "best_epoch": best_epoch, "best_val": best_score}), flush=True)
        if stale >= args.patience: break

    model.load_state_dict(best_state)
    torch.save({"architecture": model.architecture, "state_dict": best_state}, out / "best_gt_qdm_state.pt")
    val_metrics, val_probs = evaluate(model, data["val"][0], data["val"][1], device)
    old.write_task_metrics(out / "best_validation_metrics.csv", [{"variant": "ThyQC_G2D_UOT", **r} for r in val_metrics])
    (out / "best_validation_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    config = {**vars(args), "method": "ThyQC_G2D_UOT", "architecture": model.architecture,
        "input": "window probability baseline + 4 ordered sparse-frame probabilities for the GRU",
        "optimization_objective": "weighted CE on residual-corrected logits with physician and teacher pseudo-labels",
        "frozen_window_distillation": window_diagnostics,
        "reasoning_state_loss": False, "independent_chain_loss": False, "independent_kg_loss": False,
        "inference_kg_projection": False, "teacher_source_mass": "raw pre-projection five-task probabilities",
        "semantic_cost": args.semantic_cost_mode,
        "clinical_cost": "chain+kg mappings in C_clin" if args.clinical_eta else "disabled",
        "sinkhorn_solver": "transport work + marginal generalized-KL relaxation - entropy regularization",
        "window_uot_diagnostic": ("batch mean of transport work" if args.uot_loss_mode == "transport"
                                  else "full entropic UOT objective"),
        "teacher_hits": teacher_hits, "training_pseudo_count": training_pseudo_count,
        "best_epoch_by_validation": best_epoch}
    (out / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"event": "done", "best_epoch": best_epoch, "best_val_mean_macro_f1": best_score,
              "test_evaluated": False, "out_dir": str(out)}
    if not args.validation_only:
        test_metrics, test_probs = evaluate(model, data["test"][0], data["test"][1], device)
        old.write_task_metrics(out / "best_test_metrics_at_val_best.csv", [{"variant": "ThyQC_G2D_UOT", **r} for r in test_metrics])
        (out / "best_test_metrics_at_val_best.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        write_predictions(out / "best_test_predictions_at_val_best.csv", data["test"][3], data["test"][1], test_probs)
        mean = next(r for r in test_metrics if r["task"] == "five_task_mean")
        result.update({"test_evaluated": True, "test_mean_macro_f1": mean["Macro-F1"],
                       "test_mean_macro_auc": mean["Macro-AUC"]})
    print(json.dumps(result), flush=True)


if __name__ == "__main__": run()
