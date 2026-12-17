"""Quantitative numerical verification of Theorems 1-4 and Proposition 1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from vascumamba_spot.models.ssm_scan import (
    SelectiveSSMCore,
    pure_torch_selective_scan,
    zoh_discretize,
)
from vascumamba_spot.preprocessing.rppg_vascular import (
    bandpass_cardiac_signal,
    compute_hr_snr_db,
    pos_chrominance_projection,
)


def verify_theorem1_blink_and_grad() -> dict:
    torch.manual_seed(17)
    mu, eps, g_min, t_b_sec, m_k = 0.6, 0.03, 0.01, 0.40, 4.0
    d_model, d_state = 8, 4
    ssm = SelectiveSSMCore(d_model=d_model, d_state=d_state, min_decay_mu=mu, backend="pure_torch")
    a_neg = ssm.negative_a().detach()
    c_scale = torch.ones(1, 1, d_state)

    res = {}
    for fps in (25, 100):
        k_b = int(round(t_b_sec * fps))
        gamma_f = (1.0 / fps) / 0.02
        u = torch.randn(1, k_b, d_model)
        u = (u * (m_k / torch.clamp(u.norm(dim=-1, keepdim=True), min=1e-6))).detach().requires_grad_(True)
        _, h_null = pure_torch_selective_scan(
            u,
            torch.full((1, k_b, d_model), gamma_f * eps),
            a_neg,
            torch.full((1, k_b, d_state), eps / np.sqrt(d_state)),
            c_scale.expand(1, k_b, d_state),
            return_final_state=True,
        )
        _, h_aroused = pure_torch_selective_scan(
            u.detach(),
            torch.full((1, k_b, d_model), gamma_f * 1.0),
            a_neg,
            torch.full((1, k_b, d_state), 1.0 / np.sqrt(d_state)),
            c_scale.expand(1, k_b, d_state),
            return_final_state=True,
        )
        assert h_null is not None and h_aroused is not None
        h_null.norm().backward()
        assert u.grad is not None
        delta_eff_min = gamma_f * g_min * 0.5
        step_bound = gamma_f * eps * eps * m_k * np.sqrt(d_model)
        rho = float(np.exp(-mu * delta_eff_min))
        theo_bound = float(step_bound * (1.0 - rho**k_b) / (1.0 - rho))
        n_null = float(h_null.norm().item())
        n_ar = float(h_aroused.norm().item())
        res[f"{fps}fps"] = {
            "null_norm": round(n_null, 5),
            "aroused_norm": round(n_ar, 4),
            "suppression_ratio": round(n_null / max(n_ar, 1e-8), 6),
            "theo_upper_bound": round(theo_bound, 5),
            "grad_t0_norm": round(float(u.grad[0, 0].norm().item()), 6),
        }
    return res


def verify_theorem3_duhamel() -> dict:
    torch.manual_seed(42)
    tau_sec, d_model, d_state = 0.8, 6, 4
    a_neg = (-0.8 - torch.rand(d_model, d_state)).double()
    b_vec = torch.randn(d_model, d_state).double()

    def _run(fps: int) -> torch.Tensor:
        n_steps = int(round(tau_sec * fps))
        dt_f = 1.0 / fps
        t_grid = (torch.arange(n_steps, dtype=torch.float64) + 0.5) * dt_f
        alpha = 0.45 + 0.30 * torch.sin(2.0 * np.pi * 1.1 * t_grid)
        u_t = torch.sin(2.0 * np.pi * 1.7 * t_grid).unsqueeze(-1) * torch.ones(1, d_model, dtype=torch.float64)
        delta_phys = (dt_f * alpha).view(1, n_steps, 1).expand(1, n_steps, d_model)
        b_t = torch.ones(1, n_steps, d_state, dtype=torch.float64) * b_vec.mean(dim=0).view(1, 1, d_state)
        a_bar, b_bar = zoh_discretize(delta_phys, a_neg, b_t)
        h = torch.zeros(d_model, d_state, dtype=torch.float64)
        for k in range(n_steps):
            h = a_bar[0, k] * h + b_bar[0, k] * u_t[k].unsqueeze(-1)
        return h

    h_ref = _run(2000)
    fps_list = [25, 50, 100, 200, 400]
    errs = [float((_run(f) - h_ref).norm().item()) for f in fps_list]
    slope, _ = np.polyfit(np.log(fps_list), np.log(errs), 1)
    return {
        "fps": fps_list,
        "duhamel_l2_error": [round(e, 6) for e in errs],
        "empirical_convergence_order": round(float(-slope), 4),
    }


def verify_theorem4_pos() -> dict:
    fps = 50.0
    t = np.arange(500, dtype=np.float32) / fps
    pulse = np.sin(2.0 * np.pi * 1.25 * t)
    mel = np.array([95.0, 125.0, 105.0], dtype=np.float32)
    bvp_u = np.array([0.15, 1.0, 0.45], dtype=np.float32)
    illum = 1.0 + 0.35 * np.sin(2.0 * np.pi * 0.3 * t)
    spec = 2.0 * np.cos(2.0 * np.pi * 0.4 * t)[:, None] * np.ones((1, 3), dtype=np.float32)
    rgb = illum[:, None] * (mel[None, :] + pulse[:, None] * bvp_u[None, :] + spec)
    bvp_filt = bandpass_cardiac_signal(pos_chrominance_projection(rgb, fps=fps), fps=fps)
    est_bpm, snr_db = compute_hr_snr_db(bvp_filt, fps=fps)
    return {"recovered_bpm": round(float(est_bpm), 2), "true_bpm": 75.0, "snr_db": round(float(snr_db), 2)}


def main() -> None:
    payload = {
        "theorem1_blink_suppression": verify_theorem1_blink_and_grad(),
        "theorem3_duhamel_convergence": verify_theorem3_duhamel(),
        "theorem4_pos_invariance": verify_theorem4_pos(),
    }
    out_path = Path("outputs/theory_verification.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
