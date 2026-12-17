"""Zero-shot cross-dataset evaluation (train once on disjoint source dataset, evaluate on target dataset)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from vascumamba_spot.baselines.registry import build_baseline, list_baselines
from vascumamba_spot.data.cache_dataset import (
    EMOTION_TO_ID_3CLS,
    EMOTION_TO_ID_5CLS,
    CachedFeatureDataset,
    collate_variable_sequences,
)
from vascumamba_spot.data.manifests import LOSOFold, load_manifest
from vascumamba_spot.engine import compute_fold_class_weights, evaluate_fold, train_one_epoch
from vascumamba_spot.losses import VascuMambaCompositeLoss
from vascumamba_spot.models import VascuMambaConfig, VascuMambaSpot


def _build_model_by_name(name: str, num_classes: int) -> torch.nn.Module:
    if name == "vascumamba_base":
        cfg = VascuMambaConfig(
            d_kin_in=144,
            d_phys_in=36,
            d_model=128,
            num_layers=4,
            dropout=0.15,
            num_classes=num_classes,
        )
        return VascuMambaSpot(cfg)
    return build_baseline(name, d_kin_in=144, d_phys_in=36, num_classes=num_classes)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    model_choices = ["vascumamba_base", *list_baselines()]
    parser = argparse.ArgumentParser(description="Zero-shot cross-dataset subject-disjoint evaluator.")
    parser.add_argument("--src-manifest", type=Path, required=True)
    parser.add_argument("--src-cache", type=Path, required=True)
    parser.add_argument("--tgt-manifest", type=Path, required=True)
    parser.add_argument("--tgt-cache", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["vascumamba_base", "kinematic_only_mamba", "lssnet_tcn", "htnet_lite", "spotformer_lite"],
        choices=model_choices,
    )
    parser.add_argument("--emotion-scheme", choices=["3cls", "5cls"], default="3cls")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-train-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    src_recs = load_manifest(args.src_manifest)
    tgt_recs = load_manifest(args.tgt_manifest)
    src_subs = {r.subject_id for r in src_recs}
    tgt_subs = {r.subject_id for r in tgt_recs}
    overlap = src_subs & tgt_subs
    if overlap:
        raise ValueError(f"Source and target share subject IDs (use LOSO eval_cross_loso.py instead): {sorted(overlap)}")

    emotion_map = EMOTION_TO_ID_3CLS if args.emotion_scheme == "3cls" else EMOTION_TO_ID_5CLS
    num_classes = len(emotion_map)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = CachedFeatureDataset(
        src_recs,
        args.src_cache,
        emotion_scheme=args.emotion_scheme,
        training=True,
        temporal_warp_range=(0.8, 1.25),
        max_seq_len=args.max_train_len,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_variable_sequences,
    )
    pseudo_fold = LOSOFold(fold_index=0, test_subject="zero_shot_target", train_records=tuple(src_recs), test_records=tuple(tgt_recs))
    class_weights = compute_fold_class_weights(pseudo_fold, emotion_map)

    all_tgt_ds = CachedFeatureDataset(
        tgt_recs,
        args.tgt_cache,
        emotion_scheme=args.emotion_scheme,
        training=False,
    )
    all_tgt_loader = DataLoader(all_tgt_ds, batch_size=1, shuffle=False, collate_fn=collate_variable_sequences)

    sub_loaders: dict[str, DataLoader[Any]] = {}
    for sub in sorted(tgt_subs):
        sub_recs = [r for r in tgt_recs if r.subject_id == sub]
        ds = CachedFeatureDataset(sub_recs, args.tgt_cache, emotion_scheme=args.emotion_scheme, training=False)
        sub_loaders[sub] = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_variable_sequences)

    results: dict[str, Any] = {}
    metric_keys = [
        "precision_me",
        "recall_me",
        "f1_me",
        "precision_mae",
        "recall_mae",
        "f1_mae",
        "precision_all",
        "recall_all",
        "f1_all",
        "str_f1_me",
        "fp_me",
        "uf1",
        "uar",
        "accuracy",
        "ece",
    ]

    for model_name in args.models:
        _set_seed(args.seed)
        model = _build_model_by_name(model_name, num_classes).to(device)
        if not isinstance(model, torch.nn.Module):
            raise TypeError(f"Model {model_name} must be a torch.nn.Module for cross-dataset training.")
        criterion = VascuMambaCompositeLoss(class_weights=class_weights).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

        for _ in range(args.epochs):
            train_one_epoch(model, train_loader, optimizer, criterion, device)
            scheduler.step()

        overall = evaluate_fold(model, all_tgt_loader, device, emotion_map)
        folds: list[dict[str, Any]] = []
        for sub, loader in sub_loaders.items():
            metrics = evaluate_fold(model, loader, device, emotion_map)
            folds.append({"subject": sub, **metrics})

        mean_metrics = {k: float(np.mean([float(f[k]) for f in folds])) for k in metric_keys if k in folds[0]}
        std_metrics = {k: float(np.std([float(f[k]) for f in folds])) for k in metric_keys if k in folds[0]}
        results[model_name] = {
            "mean": mean_metrics,
            "std": std_metrics,
            "overall_pooled": {k: float(v) for k, v in overall.items()},
            "folds": folds,
        }
        print(
            f"[zero-shot {model_name}] F1_ME={mean_metrics['f1_me']:.4f} | F1_ALL={mean_metrics['f1_all']:.4f} "
            f"| UF1={mean_metrics['uf1']:.4f} (pooled {overall['uf1']:.4f}) | UAR={mean_metrics['uar']:.4f} "
            f"| ECE={mean_metrics['ece']:.4f}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved zero-shot cross-dataset evaluation -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
