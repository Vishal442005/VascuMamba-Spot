"""Generate publication-grade pixel-level step-by-step walkthrough PDF on real SMIC-E-long Subject 01."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from vascumamba_spot.preprocessing.landmarks import (
    FaceLandmarkStabilizer,
    estimate_rigid_stabilization_matrix,
)
from vascumamba_spot.preprocessing.optical_strain import (
    compute_cauchy_strain_tensor,
    compute_farneback_flow,
)
from vascumamba_spot.preprocessing.rppg_vascular import (
    bandpass_cardiac_signal,
    pos_chrominance_projection,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pixel-level architecture figure from real Subject 01 frames.")
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("/media/jarvis/01DB55B559EC9500/ME_Datasets/SMIC/SMIC_E_Long/SMIC_crop/SMIC_crop/s01/s01_01"),
    )
    parser.add_argument("--cache", type=Path, default=Path("cache/smic_e_long.h5"))
    parser.add_argument("--video-id", type=str, default="smic_e_long_s01_01")
    parser.add_argument(
        "--out-fig",
        type=Path,
        default=Path("paper/neurocomputing/figures/fig_pixel_walkthrough.pdf"),
    )
    args = parser.parse_args()

    torch.set_num_threads(2)
    win_start, win_end = 240, 500
    onset, apex, offset = 348, 364, 380
    apex_local = apex - win_start
    fps = 100.0
    stride_k = 2
    dt_sec = stride_k / fps

    img_paths = sorted(p for p in args.video_dir.iterdir() if p.suffix.lower() in {".bmp", ".png", ".jpg"})
    raw_frames = np.stack(
        [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in img_paths[win_start:win_end]],
        axis=0,
    )

    stabilizer = FaceLandmarkStabilizer(target_size=256)
    landmarks = stabilizer.detect_sequence_landmarks(raw_frames)
    aligned, kin_masks, vasc_masks = stabilizer.stabilize_frames(raw_frames, landmarks=landmarks)
    warp_mat = estimate_rigid_stabilization_matrix(landmarks[apex_local], target_size=256)

    # Compute dense pixel-level flow & 6-ch Cauchy strain tensor at real apex frame (364)
    g_prev = cv2.cvtColor(aligned[apex_local - 2 * stride_k], cv2.COLOR_RGB2GRAY)
    g_mid = cv2.cvtColor(aligned[apex_local - stride_k], cv2.COLOR_RGB2GRAY)
    g_curr = cv2.cvtColor(aligned[apex_local], cv2.COLOR_RGB2GRAY)

    flow_vel_prev = compute_farneback_flow(g_prev, g_mid) / dt_sec
    flow_disp_curr = compute_farneback_flow(g_mid, g_curr)
    flow_vel_curr = flow_disp_curr / dt_sec
    strain_tensor = compute_cauchy_strain_tensor(flow_vel_curr, flow_vel_prev, dt_sec=dt_sec)  # (256, 256, 6)

    # Pixel-level RGB time series from real cheek vascular ROI (right malar cheek)
    cheek_key = next((k for k in vasc_masks if "cheek" in k.lower()), list(vasc_masks.keys())[0])
    cheek_mask = vasc_masks[cheek_key] > 0
    rgb_ts = np.stack([aligned[t][cheek_mask].mean(axis=0) for t in range(len(aligned))], axis=0).astype(np.float32)
    pos_raw = pos_chrominance_projection(rgb_ts, fps=fps)
    pos_bp = bandpass_cardiac_signal(pos_raw, fps=fps)

    # Cached features + real model forward stats
    with h5py.File(args.cache, "r") as h5f:
        x_kin = h5f[args.video_id]["x_kin"][win_start:win_end]
        x_phys = h5f[args.video_id]["x_phys"][win_start:win_end]

    # Build figure: 3 rows x 4 columns (rich pixel-level breakdown)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
        }
    )
    fig = plt.figure(figsize=(13.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 0.95])

    # (A) Raw frame + 478 landmarks
    ax_a = fig.add_subplot(gs[0, 0])
    img_lm = raw_frames[apex_local].copy()
    for pt in landmarks[apex_local][::2]:
        cv2.circle(img_lm, (int(round(pt[0])), int(round(pt[1]))), 1, (0, 230, 120), -1)
    ax_a.imshow(img_lm)
    ax_a.set_title("(a) Input Frame $t{=}364$ + 478 Landmarks\n" + f"Affine Scale $s={np.hypot(warp_mat[0,0], warp_mat[0,1]):.2f}$")
    ax_a.axis("off")

    # (B) Stabilized 256x256 + Pixel ROI Masks
    ax_b = fig.add_subplot(gs[0, 1])
    roi_vis = aligned[apex_local].astype(np.float32).copy()
    kin_u = np.any(np.stack(list(kin_masks.values()), axis=0) > 0, axis=0)
    vasc_u = np.any(np.stack(list(vasc_masks.values()), axis=0) > 0, axis=0)
    roi_vis[kin_u] = 0.62 * roi_vis[kin_u] + 0.38 * np.array([20, 130, 240])
    roi_vis[vasc_u] = 0.58 * roi_vis[vasc_u] + 0.42 * np.array([220, 35, 150])
    ax_b.imshow(np.clip(roi_vis, 0, 255).astype(np.uint8))
    ax_b.set_title("(b) Stabilized $256{\\times}256$ + Pixel Masks\nBlue: 12 AU Kin | Pink: 7 Vasc (No Eyelids)")
    ax_b.axis("off")

    # (C) Dense Optical Flow Vector Field on Upper Face Patch
    ax_c = fig.add_subplot(gs[0, 2])
    y0, y1, x0, x1 = 45, 165, 50, 206
    ax_c.imshow(aligned[apex_local, y0:y1, x0:x1])
    step = 8
    yy, xx = np.mgrid[y0:y1:step, x0:x1:step]
    uu = flow_disp_curr[y0:y1:step, x0:x1:step, 0]
    vv = flow_disp_curr[y0:y1:step, x0:x1:step, 1]
    ax_c.quiver(xx - x0, yy - y0, uu, -vv, color="#00FFAA", scale=6.0, width=0.004)
    ax_c.set_title("(c) Dense Farneback Optical Flow $(u,v)$\nStride $k{=}2$ ($\\Delta t{=}20\\text{ ms}$ @ $100\\text{ fps}$)")
    ax_c.axis("off")

    # (D) Zoomed Pixel Patch with Numeric Intensity Grid
    ax_d = fig.add_subplot(gs[0, 3])
    zy, zx = 88, 92
    patch_gray = g_curr[zy : zy + 8, zx : zx + 8]
    patch_fro = strain_tensor[zy : zy + 8, zx : zx + 8, 3]
    ax_d.imshow(patch_fro, cmap="inferno")
    f_thresh = 0.65 * float(patch_fro.max())
    for r in range(8):
        for c in range(8):
            txt_col = "black" if patch_fro[r, c] > f_thresh else "white"
            ax_d.text(
                c,
                r,
                f"{patch_gray[r, c]}\n{patch_fro[r, c]:.1f}",
                ha="center",
                va="center",
                fontsize=5.2,
                color=txt_col,
            )
    ax_d.set_title("(d) $8{\\times}8$ Brow Pixel Grid\nTop: Gray $I(x,y)$ | Bot: $\\|\\dot{\\varepsilon}\\|_F$ ($\\mathrm{s}^{-1}$)")
    ax_d.set_xticks([])
    ax_d.set_yticks([])

    # Row 1: Pixel-Level Cauchy Strain Channels
    ch_specs = [
        (0, "(e) Horizontal Strain Rate $\\dot{\\varepsilon}_{xx}=\\partial \\dot{u}/\\partial x$", "coolwarm"),
        (1, "(f) Vertical Strain Rate $\\dot{\\varepsilon}_{yy}=\\partial \\dot{v}/\\partial y$", "coolwarm"),
        (2, "(g) Shear Strain Rate $\\dot{\\varepsilon}_{xy}=\\frac{1}{2}(\\partial \\dot{u}/\\partial y + \\partial \\dot{v}/\\partial x)$", "coolwarm"),
        (3, "(h) Frobenius Strain Norm $\\|\\dot{\\varepsilon}\\|_F$ ($\\mathrm{s}^{-1}$)", "inferno"),
    ]
    for col, (ch_idx, title, cmap) in enumerate(ch_specs):
        ax = fig.add_subplot(gs[1, col])
        arr = strain_tensor[:, :, ch_idx]
        if cmap == "coolwarm":
            lim = max(float(np.percentile(np.abs(arr), 98.5)), 1e-2)
            im = ax.imshow(arr, cmap=cmap, vmin=-lim, vmax=lim)
        else:
            vmax = max(float(np.percentile(arr, 99.0)), 1e-2)
            im = ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(title)
        ax.axis("off")

    # Row 2: Temporal Signals Across Window [240..500]
    frames_x = np.arange(win_start, win_end)

    # (i) Raw Cheek ROI R,G,B pixel means -> POS S1, S2 & BVP
    ax_i = fig.add_subplot(gs[2, :2])
    ax_i.axvspan(onset, offset, color="#009E73", alpha=0.15, label="GT Surprise ME [348..380]")
    for ch, lbl, col in [(0, "R mean", "#D55E00"), (1, "G mean", "#009E73"), (2, "B mean", "#0072B2")]:
        norm_c = rgb_ts[:, ch] / max(rgb_ts[:, ch].mean(), 1e-6) - 1.0
        ax_i.plot(frames_x, norm_c * 100.0, lw=1.0, alpha=0.75, color=col, label=f"$\\tilde{{c}}_{lbl[0]}$ (%)")
    ax_i.plot(frames_x, pos_bp / max(np.std(pos_bp), 1e-6), lw=1.5, color="#882255", label="POS Bandpass BVP (z)")
    ax_i.axvline(apex, color="#000000", ls="--", lw=1.1)
    y_lo, y_hi = ax_i.get_ylim()
    ax_i.set_ylim(y_lo, y_hi * 1.25)
    ax_i.set_title(f"(i) Real Vascular ROI ({cheek_key}) Normalized Pixels $\\to$ POS Chrominance BVP")
    ax_i.set_xlabel("Frame Index (100 fps)")
    ax_i.set_ylabel("Norm. Amplitude")
    ax_i.legend(loc="upper right", ncol=3, fontsize=6.5, frameon=False)

    # (j) Final Pooled Stream A (144-d), Stream B (36-d), MNC Output & Model Gate Flow
    ax_j = fig.add_subplot(gs[2, 2:])
    ax_j.axvspan(onset, offset, color="#009E73", alpha=0.15, label="GT ME [348..380]")
    kin_z = (x_kin.mean(axis=1) - x_kin.mean(axis=1).mean()) / max(x_kin.mean(axis=1).std(), 1e-6)
    phys_z = (x_phys[:, 1:28:4].mean(axis=1) - x_phys[:, 1:28:4].mean()) / max(x_phys[:, 1:28:4].std(), 1e-6)
    ax_j.plot(frames_x, kin_z, color="#0072B2", lw=1.2, label="12-AU Cauchy Strain $X_{\\mathrm{kin}}$ (z)")
    ax_j.plot(frames_x, phys_z, color="#CC79A7", lw=1.3, label="7-ROI Pulse Envelope $X_{\\mathrm{phys}}$ (z)")
    ax_j.axvline(apex, color="#000000", ls="--", lw=1.1, label="Apex Frame 364")
    yj_lo, yj_hi = ax_j.get_ylim()
    ax_j.set_ylim(yj_lo, yj_hi * 1.20)
    ax_j.set_title("(j) Pooled Dual-Stream Features Feeding Multiplicative Autonomic Bi-Mamba SSM")
    ax_j.set_xlabel("Frame Index (100 fps)")
    ax_j.set_ylabel("Standardized Magnitude (z)")
    ax_j.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=False)

    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved pixel-level walkthrough figure -> {args.out_fig}")


if __name__ == "__main__":
    main()
