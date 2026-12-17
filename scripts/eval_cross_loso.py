"""Strictly subject-disjoint LOSO cross-spectral (RGB<->NIR) and cross-FPS (100<->25 fps) evaluator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from vascumamba_spot.baselines.registry import build_baseline, list_baselines
from vascumamba_spot.data.cache_dataset import CachedFeatureDataset, collate_variable_sequences
from vascumamba_spot.data.manifests import CANONICAL_3CLS_MAP, load_manifest
from vascumamba_spot.engine import evaluate_fold, set_deterministic_seed, train_one_epoch
from vascumamba_spot.losses import VascuMambaCompositeLoss
from vascumamba_spot.losses.class_balanced import compute_effective_class_weights
from vascumamba_spot.models import VascuMambaConfig, VascuMambaSpot


def make_model(name: str, num_classes: int = 3) -> torch.nn.Module:
    if name == "vascumamba_base":
        return VascuMambaSpot(VascuMambaConfig(num_classes=num_classes, d_model=128, num_layers=3))
    return build_baseline(name, num_classes=num_classes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Subject-disjoint cross-modal/cross-FPS LOSO evaluator.")
    parser.add_argument("--src-manifest", required=True, type=Path)
    parser.add_argument("--src-cache", required=True, type=Path)
    parser.add_argument("--tgt-manifest", required=True, type=Path)
    parser.add_argument("--tgt-cache", required=True, type=Path)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["vascumamba_base", "kinematic_only_mamba", "spotformer_lite", "lssnet_tcn"],
        choices=["vascumamba_base", *list_baselines()],
    )
    parser.add_argument("--emotion-scheme", default="3cls", choices=["3cls", "5cls"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-train-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold-subject", type=str, default=None, help="Run only one held-out subject.")
    parser.add_argument("--merge-parts", nargs="+", type=Path, default=None, help="Merge partial per-subject JSONs.")
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)

    if args.merge_parts:
        merged: dict[str, dict] = {}
        for p in args.merge_parts:
            part = json.loads(p.read_text(encoding="utf-8"))
            for m_name, m_data in part.items():
                merged.setdefault(m_name, []).extend(m_data["folds"])
        final: dict[str, dict] = {}
        for m_name, flds in merged.items():
            flds_sorted = sorted(flds, key=lambda x: x["subject"])
            keys = [k for k in flds_sorted[0].keys() if k != "subject"]
            final[m_name] = {
                "mean": {k: float(np.mean([f[k] for f in flds_sorted])) for k in keys},
                "std": {k: float(np.std([f[k] for f in flds_sorted])) for k in keys},
                "folds": flds_sorted,
            }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(final, indent=2), encoding="utf-8")
        print(f"Merged cross-LOSO ({len(final)} models) -> {args.out_json}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_recs = load_manifest(args.src_manifest)
    tgt_recs = load_manifest(args.tgt_manifest)
    num_classes = 3 if args.emotion_scheme == "3cls" else 5

    tgt_subjects = [args.fold_subject] if args.fold_subject else sorted({r.subject_id for r in tgt_recs})
    results: dict[str, dict] = {}
    if args.out_json.exists() and not args.fold_subject:
        results = json.loads(args.out_json.read_text(encoding="utf-8"))

    for model_name in args.models:
        if model_name in results and not args.fold_subject:
            continue
        fold_metrics: list[dict] = []
        for test_sub in tgt_subjects:
            train_recs = [r for r in src_recs if r.subject_id != test_sub]
            test_recs = [r for r in tgt_recs if r.subject_id == test_sub]
            assert all(r.subject_id != test_sub for r in train_recs), "Subject leakage!"
            set_deterministic_seed(args.seed)

            train_ds = CachedFeatureDataset(
                train_recs, args.src_cache, emotion_scheme=args.emotion_scheme, max_seq_len=args.max_train_len, training=True
            )
            test_ds = CachedFeatureDataset(test_recs, args.tgt_cache, emotion_scheme=args.emotion_scheme, training=False)
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_variable_sequences)
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_sequences)

            model = make_model(model_name, num_classes=num_classes).to(device)
            counts = [0] * num_classes
            for r in train_recs:
                for ann in r.annotations:
                    key = ann.emotion_raw.strip().lower()
                    if args.emotion_scheme == "3cls":
                        key = CANONICAL_3CLS_MAP.get(key, key)
                    idx = train_ds.emotion_map.get(key, -1)
                    if idx >= 0:
                        counts[idx] += 1
            cls_w = compute_effective_class_weights(counts)
            criterion = VascuMambaCompositeLoss(class_weights=cls_w).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
            for _ in range(args.epochs):
                train_one_epoch(model, train_loader, optimizer, criterion, device)

            m = evaluate_fold(model, test_loader, device, train_ds.emotion_map)
            fold_metrics.append({"subject": test_sub, **m})
            print(f"[{model_name} | test={test_sub}] F1_ME={m['f1_me']:.4f} UF1={m['uf1']:.4f} UAR={m['uar']:.4f} ECE={m['ece']:.4f}", flush=True)
            del model, criterion, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()

        keys = [k for k in fold_metrics[0].keys() if k != "subject"]
        results[model_name] = {
            "mean": {k: float(np.mean([f[k] for f in fold_metrics])) for k in keys},
            "std": {k: float(np.std([f[k] for f in fold_metrics])) for k in keys},
            "folds": fold_metrics,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
