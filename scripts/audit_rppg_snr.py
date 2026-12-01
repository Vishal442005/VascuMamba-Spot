"""Phase I Verification Gate: audit rPPG HR SNR (>8 dB) and optional BIOPAC correlation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from vascumamba_spot.data.manifests import load_manifest
from vascumamba_spot.preprocessing.biopac_sync import audit_rppg_against_biopac
from vascumamba_spot.preprocessing.rppg_vascular import (
    bandpass_cardiac_signal,
    compute_hr_snr_db,
    pos_chrominance_projection,
)


def run_synthetic_audit(fps: float = 50.0, duration_sec: float = 10.0) -> dict[str, object]:
    """Audit RGB POS rPPG SNR under facial jitter & monochrome BCG fallback without external datasets."""
    n = int(fps * duration_sec)
    t = np.arange(n, dtype=np.float32) / fps
    true_hz = 1.25  # 75 BPM
    pulse = np.sin(2.0 * np.pi * true_hz * t)
    illum = 1.0 + 0.25 * np.sin(2.0 * np.pi * 0.25 * t)
    melanin = np.array([105.0, 130.0, 110.0], dtype=np.float32)
    bvp_vec = np.array([0.15, 1.0, 0.45], dtype=np.float32)

    rng = np.random.default_rng(42)
    jitter_results = []
    for jitter_amp in [0.0, 0.5, 1.5, 3.0]:
        motion_noise = jitter_amp * rng.normal(0.0, 0.25, size=(n, 3)).astype(np.float32)
        rgb = illum[:, None] * (melanin[None, :] + pulse[:, None] * bvp_vec[None, :]) + motion_noise
        bvp = bandpass_cardiac_signal(pos_chrominance_projection(rgb, fps=fps), fps=fps)
        est_bpm, snr_db = compute_hr_snr_db(bvp, fps=fps)
        jitter_results.append(
            {
                "jitter_px": jitter_amp,
                "est_bpm": round(float(est_bpm), 2),
                "snr_db": round(float(snr_db), 2),
            }
        )

    # Monochrome / NIR BCG intensity fallback check
    mono_sig = 120.0 + 1.2 * pulse + rng.normal(0.0, 0.3, size=n).astype(np.float32)
    mono_filt = bandpass_cardiac_signal(mono_sig - mono_sig.mean(), fps=fps)
    mono_bpm, mono_snr_db = compute_hr_snr_db(mono_filt, fps=fps)

    # Synthetic BIOPAC correlation check
    env = 1.0 + 0.8 * ((t >= 3.0) & (t <= 4.0)).astype(np.float32)
    me_mask = (t >= 3.0) & (t <= 4.0)
    biopac_ppg = np.sin(2.0 * np.pi * true_hz * t)
    res = audit_rppg_against_biopac(
        bandpass_cardiac_signal(pos_chrominance_projection(illum[:, None] * (melanin[None, :] + pulse[:, None] * bvp_vec[None, :]), fps=fps), fps=fps),
        env,
        biopac_ppg,
        fps=fps,
        me_frame_mask=me_mask,
    )

    return {
        "mode": "synthetic_audit",
        "rgb_jitter_sweep": jitter_results,
        "mono_bcg_fallback": {
            "est_bpm": round(float(mono_bpm), 2),
            "snr_db": round(float(mono_snr_db), 2),
            "non_degenerate": bool(np.isfinite(mono_snr_db) and mono_snr_db > 0.0),
        },
        "synthetic_biopac": {
            "hr_abs_err_bpm": round(float(res.hr_abs_err_bpm), 2),
            "me_vs_non_me_auc": round(float(res.me_vs_non_me_auc), 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase I rPPG SNR & BIOPAC ground-truth audit.")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--synthetic-audit", action="store_true", help="Run synthetic SNR & BCG fallback audit.")
    parser.add_argument("--snr-threshold-db", type=float, default=8.0)
    parser.add_argument("--out-report", type=Path, default=Path("outputs/phase1_rppg_audit.json"))
    args = parser.parse_args()

    if args.synthetic_audit or args.manifest is None or args.cache is None:
        report = run_synthetic_audit()
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    records = load_manifest(args.manifest)
    rgb_snrs: list[float] = []
    biopac_corrs: list[float] = []
    biopac_aucs: list[float] = []

    with h5py.File(args.cache, "r") as h5f:
        for rec in records:
            if rec.video_id not in h5f or not rec.has_rgb:
                continue
            grp = h5f[rec.video_id]
            x_phys = grp["x_phys"][:]
            fps = float(grp.attrs["fps"])
            # Average normalized BVP across 7 ROIs (channels 0, 4, 8, ..., 24) and envelope (1, 5, ...)
            bvp = x_phys[:, 0:28:4].mean(axis=1)
            env = x_phys[:, 1:28:4].mean(axis=1)
            _, snr_db = compute_hr_snr_db(bvp, fps=fps)
            rgb_snrs.append(snr_db)

            if "biopac_ppg" in grp:
                me_mask = np.zeros(len(bvp), dtype=bool)
                for a in rec.annotations:
                    if a.expr_type == "ME":
                        me_mask[a.onset : min(len(bvp), a.offset + 1)] = True
                res = audit_rppg_against_biopac(bvp, env, grp["biopac_ppg"][:], fps=fps, me_frame_mask=me_mask)
                biopac_corrs.append(res.envelope_pearson_r)
                biopac_aucs.append(res.me_vs_non_me_auc)

    mean_snr = float(np.mean(rgb_snrs)) if rgb_snrs else -30.0
    report = {
        "num_rgb_videos": len(rgb_snrs),
        "mean_snr_db": mean_snr,
        "passes_snr_gate": mean_snr >= args.snr_threshold_db,
        "mean_biopac_r": float(np.mean(biopac_corrs)) if biopac_corrs else None,
        "mean_me_vs_non_me_auc": float(np.mean(biopac_aucs)) if biopac_aucs else None,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
