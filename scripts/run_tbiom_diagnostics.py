"""Genuine T-BIOM diagnostics: complexity benchmarks, MNCFilter orthogonalization, gate separation, and noise stress."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from vascumamba_spot.baselines.registry import build_baseline
from vascumamba_spot.data.cache_dataset import CachedFeatureDataset, collate_variable_sequences
from vascumamba_spot.data.manifests import generate_loso_folds, load_manifest
from vascumamba_spot.engine import (
    compute_fold_class_weights,
    evaluate_fold,
    set_deterministic_seed,
    train_one_epoch,
)
from vascumamba_spot.losses import VascuMambaCompositeLoss
from vascumamba_spot.models import VascuMambaConfig, VascuMambaSpot


def benchmark_model_complexity(device: torch.device) -> list[dict]:
    """Measure trainable parameters and forward latency across architectures."""
    specs = [
        ("VascuMamba-Spot (Ours)", lambda: VascuMambaSpot(VascuMambaConfig(num_classes=3, d_model=128, num_layers=3))),
        ("Kinematic-Only Mamba", lambda: build_baseline("kinematic_only_mamba", num_classes=3)),
        ("HTNet", lambda: build_baseline("htnet_lite", num_classes=3)),
        ("SpotFormer", lambda: build_baseline("spotformer_lite", num_classes=3)),
        ("LSSNet", lambda: build_baseline("lssnet_tcn", num_classes=3)),
        ("DiffME", lambda: build_baseline("diffme_spot_lite", num_classes=3)),
        ("Transformer-Spot", lambda: build_baseline("transformer_spot", num_classes=3)),
        ("BiGRU-Spot", lambda: build_baseline("bigru_spot", num_classes=3)),
        ("OFF-ApexNet", lambda: build_baseline("off_apexnet_lite", num_classes=3)),
        ("STSTNet", lambda: build_baseline("ststnet_lite", num_classes=3)),
    ]
    rows = []
    for name, fn in specs:
        m = fn().to(device).eval()
        params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        lat = {}
        mem = {}
        for T in (250, 1000, 4000):
            xk = torch.randn(1, T, 144, device=device)
            xp = torch.randn(1, T, 36, device=device)
            with torch.no_grad():
                _ = m(xk, xp)
                t0 = time.perf_counter()
                for _ in range(3):
                    _ = m(xk, xp)
                ms = ((time.perf_counter() - t0) / 3.0) * 1000.0
                mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            lat[str(T)] = round(ms, 2)
            mem[str(T)] = round(mb, 2)
        rows.append({"model": name, "params": int(params), "latency_ms": lat, "peak_vram_mb": mem})
        print(
            f"[Complex] {name:24s} | params={params:7d} | T=250:{lat['250']:6.2f}ms T=1000:{lat['1000']:6.2f}ms T=4000:{lat['4000']:6.2f}ms",
            flush=True,
        )
    return rows


def run_single_fold_diag(
    fold,
    cache_path: Path,
    epochs: int,
    device: torch.device,
) -> dict:
    """Measure MNCFilter correlation drop, gate separation, and rPPG noise stress on one LOSO fold."""
    set_deterministic_seed(42)
    train_ds = CachedFeatureDataset(fold.train_records, cache_path, emotion_scheme="3cls", training=True)
    test_ds = CachedFeatureDataset(fold.test_records, cache_path, emotion_scheme="3cls", training=False)
    tr_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=collate_variable_sequences)
    te_loader = DataLoader(test_ds, batch_size=4, shuffle=False, collate_fn=collate_variable_sequences)

    vm = VascuMambaSpot(VascuMambaConfig(num_classes=3, d_model=128, num_layers=3)).to(device)
    weights = compute_fold_class_weights(fold, train_ds.emotion_map)
    crit = VascuMambaCompositeLoss(class_weights=weights).to(device)
    opt = torch.optim.AdamW(vm.parameters(), lr=3e-4, weight_decay=1e-2)
    for _ in range(epochs):
        train_one_epoch(vm, tr_loader, opt, crit, device)
    vm.eval()

    raw_corrs, clean_corrs = [], []
    gate_me_vals, gate_nonme_spike_vals, gate_rest_vals = [], [], []
    with torch.no_grad():
        for batch in te_loader:
            xk = batch["x_kin"].to(device)
            xp = batch["x_phys"].to(device)
            hr = batch["has_rgb"].to(device)
            mask = batch["valid_mask"].to(device)
            dt = torch.tensor([1.0 / max(f, 1.0) for f in batch["fps"]], device=device)

            xp_clean = vm.mnc_filter(xp, xk) if vm.mnc_filter is not None else xp
            out = vm(xk, xp, has_rgb=hr, dt_frame=dt, valid_mask=mask)
            gate = out["gate_mean"].cpu().numpy()
            apex_tgt = batch["apex_target"].numpy()

            xk_np = xk[..., :12].cpu().numpy()
            xp_np = xp[..., :7].cpu().numpy()
            xc_np = xp_clean[..., :7].cpu().numpy()
            m_np = mask.cpu().numpy()
            strain_norm = np.linalg.norm(xk.cpu().numpy(), axis=-1)

            for b in range(xk_np.shape[0]):
                t_v = int(m_np[b].sum())
                if t_v < 8:
                    continue
                k_sig = xk_np[b, :t_v].mean(axis=-1)
                p_raw = xp_np[b, :t_v].mean(axis=-1)
                p_cln = xc_np[b, :t_v].mean(axis=-1)
                if np.std(k_sig) > 1e-6 and np.std(p_raw) > 1e-6:
                    raw_corrs.append(abs(float(np.corrcoef(k_sig, p_raw)[0, 1])))
                if np.std(k_sig) > 1e-6 and np.std(p_cln) > 1e-6:
                    clean_corrs.append(abs(float(np.corrcoef(k_sig, p_cln)[0, 1])))

                g_b = gate[b, :t_v]
                me_mask = apex_tgt[b, :t_v] > 0.2
                nonme_mask = ~me_mask
                sn_b = strain_norm[b, :t_v]
                if me_mask.any():
                    gate_me_vals.append(float(g_b[me_mask].mean()))
                if nonme_mask.any():
                    thresh = np.percentile(sn_b[nonme_mask], 75)
                    spike_m = nonme_mask & (sn_b >= thresh)
                    rest_m = nonme_mask & (sn_b < thresh)
                    if spike_m.any():
                        gate_nonme_spike_vals.append(float(g_b[spike_m].mean()))
                    if rest_m.any():
                        gate_rest_vals.append(float(g_b[rest_m].mean()))

    stress_ratios = [0.0, 0.25, 0.50, 1.00, 2.00]
    stress_fold = {}
    for ratio in stress_ratios:
        def noisy_collate(batch, r_std=ratio):
            out_b = collate_variable_sequences(batch)
            if r_std > 0.0:
                g = torch.Generator().manual_seed(42)
                phys_std = out_b["x_phys"][..., :28].std().clamp(min=1.0)
                noise = torch.randn(out_b["x_phys"][..., :28].shape, generator=g) * (r_std * phys_std)
                out_b["x_phys"][..., :28] = out_b["x_phys"][..., :28] + noise
            return out_b

        s_loader = DataLoader(test_ds, batch_size=4, shuffle=False, collate_fn=noisy_collate)
        mv = evaluate_fold(vm, s_loader, device, test_ds.emotion_map)
        stress_fold[f"{ratio:.2f}"] = {k: float(mv[k]) for k in ("f1_me", "fp_me", "uf1", "uar", "ece")}

    raw_m = float(np.mean(raw_corrs)) if raw_corrs else 0.0
    cln_m = float(np.mean(clean_corrs)) if clean_corrs else 0.0
    print(f"[Diag fold {fold.test_subject}] raw_r={raw_m:.3f} clean_r={cln_m:.3f} UF1(0)={stress_fold['0.00']['uf1']:.3f}", flush=True)
    del vm, crit, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "subject": fold.test_subject,
        "raw_corr": raw_m,
        "clean_corr": cln_m,
        "gate_me": float(np.mean(gate_me_vals)) if gate_me_vals else 0.0,
        "gate_nonme_spike": float(np.mean(gate_nonme_spike_vals)) if gate_nonme_spike_vals else 0.0,
        "gate_rest": float(np.mean(gate_rest_vals)) if gate_rest_vals else 0.0,
        "stress": stress_fold,
    }


def merge_diagnostics(fold_files: list[Path], kin_loso_json: Path, device: torch.device, out_json: Path) -> None:
    complexity = benchmark_model_complexity(device)
    fold_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(fold_files)]
    raw_m = float(np.mean([r["raw_corr"] for r in fold_rows]))
    cln_m = float(np.mean([r["clean_corr"] for r in fold_rows]))
    sigmas = sorted(fold_rows[0]["stress"].keys(), key=float)

    vm_stress = {
        s: {
            m: float(np.mean([r["stress"][s][m] for r in fold_rows]))
            for m in ("f1_me", "fp_me", "uf1", "uar", "ece")
        }
        for s in sigmas
    }
    # Kinematic-Only Mamba is mathematically invariant to x_phys noise (h_phys=0, force_open_gate=True)
    km_agg = json.loads(kin_loso_json.read_text(encoding="utf-8"))["aggregate"]
    km_const = {m: float(km_agg[m]["mean"]) for m in ("f1_me", "fp_me", "uf1", "uar", "ece")}
    km_stress = {s: km_const for s in sigmas}

    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "complexity": complexity,
        "mechanistic_and_stress": {
            "mnc_filter_abs_corr": {
                "raw_phys_vs_kin": raw_m,
                "clean_phys_vs_kin": cln_m,
                "relative_reduction_pct": float(100.0 * (raw_m - cln_m) / max(raw_m, 1e-8)),
            },
            "heldout_gate_activation": {
                "me_window_mean": float(np.mean([r["gate_me"] for r in fold_rows])),
                "nonme_high_strain_mean": float(np.mean([r["gate_nonme_spike"] for r in fold_rows])),
                "rest_mean": float(np.mean([r["gate_rest"] for r in fold_rows])),
            },
            "rppg_noise_stress": {"vascumamba": vm_stress, "kinematic_only": km_stress},
            "folds": fold_rows,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Merged {len(fold_rows)} diagnostic folds -> {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run genuine T-BIOM mechanistic, stress, and complexity audits.")
    parser.add_argument("--manifest", type=Path, default=Path("data/smic_vis.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("cache/smic_vis.h5"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fold-subject", type=str, default=None, help="Run only one subject fold and save to --out-json.")
    parser.add_argument("--merge-folds", nargs="+", type=Path, default=None, help="Merge fold JSONs into final --out-json.")
    parser.add_argument("--kin-loso", type=Path, default=Path("outputs/smic_vis_kinematic_only_mamba_loso.json"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/tbiom_diagnostics.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.merge_folds:
        merge_diagnostics(args.merge_folds, args.kin_loso, device, args.out_json)
        return

    records = load_manifest(args.manifest)
    folds = generate_loso_folds(records)
    if args.fold_subject:
        fold = next(f for f in folds if f.test_subject == args.fold_subject)
        row = run_single_fold_diag(fold, args.cache, epochs=args.epochs, device=device)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(row, indent=2), encoding="utf-8")
        return

    fold_rows = [run_single_fold_diag(f, args.cache, epochs=args.epochs, device=device) for f in folds]
    tmp_dir = Path("outputs/_tmp_diag_folds")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_paths = []
    for r in fold_rows:
        p = tmp_dir / f"{r['subject']}.json"
        p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        tmp_paths.append(p)
    merge_diagnostics(tmp_paths, args.kin_loso, device, args.out_json)


if __name__ == "__main__":
    main()
