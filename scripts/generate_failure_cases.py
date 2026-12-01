"""Generate Figure 3 qualitative strips: True ME vs Un-aroused Blink vs Hard Failure Case."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.generate_teaser_demo import make_synthetic_batch, train_quick
from vascumamba_spot.engine import set_deterministic_seed
from vascumamba_spot.models import VascuMambaConfig, VascuMambaSpot
from vascumamba_spot.visualization.plots import set_pub_style


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate qualitative failure-case strip (Figure 3).")
    parser.add_argument("--out-fig", type=Path, default=Path("paper/figures/fig3_failure_cases.pdf"))
    args = parser.parse_args()

    set_deterministic_seed(42)
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    train_batch = make_synthetic_batch(rng, batch_size=8, seq_len=120)

    kin_only = VascuMambaSpot(VascuMambaConfig(d_model=32, num_layers=2, kinematic_only=True, use_autonomic_gate=False))
    vascu = VascuMambaSpot(VascuMambaConfig(d_model=32, num_layers=2))
    train_quick(kin_only, train_batch, steps=45)
    train_quick(vascu, train_batch, steps=45)
    kin_only.eval()
    vascu.eval()

    seq_len, fps = 100, 50.0
    t = np.arange(seq_len, dtype=np.float32) / fps

    def _run_case(
        strain_burst: tuple[int, int, float],
        phys_burst: tuple[int, int, float] | None,
        has_rgb: float = 1.0,
        seed: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = np.random.default_rng(seed)
        xk = r.normal(0.0, 0.06, size=(1, seq_len, 144)).astype(np.float32)
        xp = r.normal(0.0, 0.06, size=(1, seq_len, 36)).astype(np.float32)
        xp[:, :, -1] = has_rgb
        s0, s1, amp_k = strain_burst
        xk[0, s0:s1, :] += amp_k
        if phys_burst is not None:
            p0, p1, amp_p = phys_burst
            xp[0, p0:p1, :28] += amp_p
        with torch.no_grad():
            hr = torch.tensor([has_rgb], dtype=torch.float32)
            ok = kin_only(torch.from_numpy(xk), torch.from_numpy(xp), has_rgb=hr)
            ov = vascu(torch.from_numpy(xk), torch.from_numpy(xp), has_rgb=hr)
        return (
            xk[0].mean(axis=1),
            xp[0, :, :28].mean(axis=1),
            ov["gate_mean"].squeeze(0).numpy(),
            ok["apex_prob"].squeeze(0).numpy(),
            ov["apex_prob"].squeeze(0).numpy(),
        )

    cases = [
        (
            "(a) True Positive: Suppressed ME\n(RGB, Strain + Autonomic Arousal)",
            _run_case((40, 54, 2.0), (36, 58, 1.6), has_rgb=1.0, seed=11),
            (0.80, 1.08),
            "#009E73",
        ),
        (
            "(b) True Negative: Un-aroused Blink\n(RGB, Gate Suppresses False Alarm)",
            _run_case((40, 50, 2.3), None, has_rgb=1.0, seed=22),
            (0.80, 1.00),
            "#0072B2",
        ),
        (
            "(c) Hard Failure: Mono Fallback + Blink\n(has_rgb=0, Gate Floor g_min=0.50)",
            _run_case((40, 50, 2.4), (42, 49, 0.7), has_rgb=0.0, seed=33),
            (0.80, 1.00),
            "#D55E00",
        ),
    ]

    set_pub_style()
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 5.4), sharex=True, constrained_layout=True)

    for col, (title, (strain, rppg, gate, p_kin, p_vascu), (w0, w1), span_col) in enumerate(cases):
        for row in range(3):
            axes[row, col].axvspan(w0, w1, color=span_col, alpha=0.14)
        axes[0, col].plot(t, strain, color="#0072B2", lw=1.2, label="Optical Strain")
        axes[0, col].plot(t, rppg, color="#CC79A7", lw=1.0, alpha=0.85, label="rPPG / Mono")
        axes[0, col].set_title(title, fontsize=8.5)
        if col == 0:
            axes[0, col].set_ylabel("Input Signals")
            axes[0, col].legend(loc="upper left", fontsize=7, frameon=False)

        axes[1, col].plot(t, gate, color="#009E73", lw=1.3)
        axes[1, col].set_ylim(-0.05, 1.05)
        if col == 0:
            axes[1, col].set_ylabel(r"Gate $g_t^{\mathrm{eff}}$")

        axes[2, col].plot(t, p_kin, color="#D55E00", ls="--", lw=1.2, label="Kinematic-Only")
        axes[2, col].plot(t, p_vascu, color="#000000", lw=1.4, label="VascuMamba-Spot")
        axes[2, col].set_ylim(-0.05, 1.05)
        axes[2, col].set_xlabel("Time (s)")
        if col == 0:
            axes[2, col].set_ylabel(r"Apex $\hat{p}_t$")
            axes[2, col].legend(loc="upper left", fontsize=7, frameon=False)

    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig)
    plt.close(fig)
    print(f"Saved qualitative failure-case strip -> {args.out_fig}")


if __name__ == "__main__":
    main()
