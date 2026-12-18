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
    parser.add_argument(
        "--out-split-dir",
        type=Path,
        default=None,
        help="Optional directory to write 3 focused step-by-step figures instead of a single combined plot.",
    )
    parser.add_argument(
        "--out-granular-dir",
        type=Path,
        default=None,
        help="Optional directory to write 6 ultra-clear 1- or 2-panel figures for maximum legibility.",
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

    def _set_bottom_caption(ax, text: str, pad: float = 5.0, keep_spines: bool = False) -> None:
        ax.set_xticks([])
        ax.set_yticks([])
        if not keep_spines:
            for sp in ax.spines.values():
                sp.set_visible(False)
        ax.set_xlabel(text, labelpad=pad)

    # Helper drawing closures so combined and split figures share identical plotting logic
    def _draw_step1_panels(axes_row: list, grid_fontsize: float = 5.2) -> None:
        img_lm = raw_frames[apex_local].copy()
        for pt in landmarks[apex_local][::2]:
            cv2.circle(img_lm, (int(round(pt[0])), int(round(pt[1]))), 1, (0, 230, 120), -1)
        axes_row[0].imshow(img_lm)
        _set_bottom_caption(
            axes_row[0],
            "(a) Input Frame $t{=}364$ + 478 Landmarks\n"
            + f"Affine Scale $s={np.hypot(warp_mat[0,0], warp_mat[0,1]):.2f}$",
        )

        roi_vis = aligned[apex_local].astype(np.float32).copy()
        kin_u = np.any(np.stack(list(kin_masks.values()), axis=0) > 0, axis=0)
        vasc_u = np.any(np.stack(list(vasc_masks.values()), axis=0) > 0, axis=0)
        roi_vis[kin_u] = 0.62 * roi_vis[kin_u] + 0.38 * np.array([20, 130, 240])
        roi_vis[vasc_u] = 0.58 * roi_vis[vasc_u] + 0.42 * np.array([220, 35, 150])
        axes_row[1].imshow(np.clip(roi_vis, 0, 255).astype(np.uint8))
        _set_bottom_caption(axes_row[1], "(b) Stabilized $256{\\times}256$ + Pixel Masks\nBlue: 12 AU Kin | Pink: 7 Vasc (No Eyelids)")

        y0, y1, x0, x1 = 45, 165, 50, 206
        axes_row[2].imshow(aligned[apex_local, y0:y1, x0:x1])
        step = 8
        yy, xx = np.mgrid[y0:y1:step, x0:x1:step]
        uu = flow_disp_curr[y0:y1:step, x0:x1:step, 0]
        vv = flow_disp_curr[y0:y1:step, x0:x1:step, 1]
        axes_row[2].quiver(xx - x0, yy - y0, uu, -vv, color="#00FFAA", scale=6.0, width=0.004)
        _set_bottom_caption(axes_row[2], "(c) Dense Farneback Optical Flow $(u,v)$\nStride $k{=}2$ ($\\Delta t{=}20\\text{ ms}$ @ $100\\text{ fps}$)")

        zy, zx = 88, 92
        patch_gray = g_curr[zy : zy + 8, zx : zx + 8]
        patch_fro = strain_tensor[zy : zy + 8, zx : zx + 8, 3]
        axes_row[3].imshow(patch_fro, cmap="inferno")
        f_thresh = 0.65 * float(patch_fro.max())
        for r in range(8):
            for c in range(8):
                txt_col = "black" if patch_fro[r, c] > f_thresh else "white"
                axes_row[3].text(
                    c,
                    r,
                    f"{patch_gray[r, c]}\n{patch_fro[r, c]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=grid_fontsize,
                    color=txt_col,
                )
        _set_bottom_caption(axes_row[3], "(d) $8{\\times}8$ Brow Pixel Grid\nTop: Gray $I(x,y)$ | Bot: $\\|\\dot{\\varepsilon}\\|_F$ ($\\mathrm{s}^{-1}$)", keep_spines=True)

    def _draw_step2_panels(fig_obj, axes_row: list, prefix_letters: tuple[str, ...]) -> None:
        ch_specs = [
            (0, f"({prefix_letters[0]}) Horizontal Strain Rate $\\dot{{\\varepsilon}}_{{xx}}=\\partial \\dot{{u}}/\\partial x$", "coolwarm"),
            (1, f"({prefix_letters[1]}) Vertical Strain Rate $\\dot{{\\varepsilon}}_{{yy}}=\\partial \\dot{{v}}/\\partial y$", "coolwarm"),
            (2, f"({prefix_letters[2]}) Shear Strain Rate $\\dot{{\\varepsilon}}_{{xy}}=\\frac{{1}}{{2}}(\\partial \\dot{{u}}/\\partial y + \\partial \\dot{{v}}/\\partial x)$", "coolwarm"),
            (3, f"({prefix_letters[3]}) Frobenius Strain Norm $\\|\\dot{{\\varepsilon}}\\|_F$ ($\\mathrm{{s}}^{{-1}}$)", "inferno"),
        ]
        for col, (ch_idx, title, cmap) in enumerate(ch_specs):
            ax = axes_row[col]
            arr = strain_tensor[:, :, ch_idx]
            if cmap == "coolwarm":
                lim = max(float(np.percentile(np.abs(arr), 98.5)), 1e-2)
                im = ax.imshow(arr, cmap=cmap, vmin=-lim, vmax=lim)
            else:
                vmax = max(float(np.percentile(arr, 99.0)), 1e-2)
                im = ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=vmax)
            fig_obj.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            _set_bottom_caption(ax, title)

    def _draw_step3_panels(ax_left, ax_right, letter_l: str = "i", letter_r: str = "j", leg_fs: float = 6.8) -> None:
        frames_x = np.arange(win_start, win_end)
        ax_left.axvspan(onset, offset, color="#009E73", alpha=0.15, label="GT Surprise ME [348..380]")
        for ch, lbl, col in [(0, "R mean", "#D55E00"), (1, "G mean", "#009E73"), (2, "B mean", "#0072B2")]:
            norm_c = rgb_ts[:, ch] / max(rgb_ts[:, ch].mean(), 1e-6) - 1.0
            ax_left.plot(frames_x, norm_c * 100.0, lw=1.0, alpha=0.75, color=col, label=f"$\\tilde{{c}}_{lbl[0]}$ (%)")
        ax_left.plot(frames_x, pos_bp / max(np.std(pos_bp), 1e-6), lw=1.5, color="#882255", label="POS Bandpass BVP (z)")
        ax_left.axvline(apex, color="#000000", ls="--", lw=1.1)
        y_lo, y_hi = ax_left.get_ylim()
        ax_left.set_ylim(y_lo, y_hi * 1.25)
        ax_left.set_xlabel(f"Frame Index (100 fps)\n({letter_l}) Real Vascular ROI ({cheek_key}) Normalized Pixels $\\to$ POS Chrominance BVP", labelpad=5)
        ax_left.set_ylabel("Norm. Amplitude")
        ax_left.legend(loc="upper right", ncol=3, fontsize=leg_fs, frameon=False)

        ax_right.axvspan(onset, offset, color="#009E73", alpha=0.15, label="GT ME [348..380]")
        kin_z = (x_kin.mean(axis=1) - x_kin.mean(axis=1).mean()) / max(x_kin.mean(axis=1).std(), 1e-6)
        phys_z = (x_phys[:, 1:28:4].mean(axis=1) - x_phys[:, 1:28:4].mean()) / max(x_phys[:, 1:28:4].std(), 1e-6)
        ax_right.plot(frames_x, kin_z, color="#0072B2", lw=1.2, label="12-AU Cauchy Strain $X_{\\mathrm{kin}}$ (z)")
        ax_right.plot(frames_x, phys_z, color="#CC79A7", lw=1.3, label="7-ROI Pulse Envelope $X_{\\mathrm{phys}}$ (z)")
        ax_right.axvline(apex, color="#000000", ls="--", lw=1.1, label="Apex Frame 364")
        yj_lo, yj_hi = ax_right.get_ylim()
        ax_right.set_ylim(yj_lo, yj_hi * 1.20)
        ax_right.set_xlabel(f"Frame Index (100 fps)\n({letter_r}) Pooled Dual-Stream Features Feeding Multiplicative Autonomic Bi-Mamba SSM", labelpad=5)
        ax_right.set_ylabel("Standardized Magnitude (z)")
        ax_right.legend(loc="upper right", ncol=2, fontsize=leg_fs, frameon=False)

    if args.out_granular_dir is not None:
        args.out_granular_dir.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.size": 10,
                "axes.titlesize": 10.5,
                "axes.labelsize": 10,
            }
        )

        # w1: Input landmarks + Canonical ROI masks (2 large panels)
        fw1, aw1 = plt.subplots(1, 2, figsize=(8.8, 4.0), constrained_layout=True)
        img_lm = raw_frames[apex_local].copy()
        for pt in landmarks[apex_local][::2]:
            cv2.circle(img_lm, (int(round(pt[0])), int(round(pt[1]))), 2, (0, 235, 120), -1)
        aw1[0].imshow(img_lm)
        _set_bottom_caption(
            aw1[0],
            "(a) Input Frame $t{=}364$ + 478 Landmarks\n"
            + f"Affine Scale $s={np.hypot(warp_mat[0,0], warp_mat[0,1]):.2f}$",
        )

        roi_vis = aligned[apex_local].astype(np.float32).copy()
        kin_u = np.any(np.stack(list(kin_masks.values()), axis=0) > 0, axis=0)
        vasc_u = np.any(np.stack(list(vasc_masks.values()), axis=0) > 0, axis=0)
        roi_vis[kin_u] = 0.62 * roi_vis[kin_u] + 0.38 * np.array([20, 130, 240])
        roi_vis[vasc_u] = 0.58 * roi_vis[vasc_u] + 0.42 * np.array([220, 35, 150])
        aw1[1].imshow(np.clip(roi_vis, 0, 255).astype(np.uint8))
        _set_bottom_caption(aw1[1], "(b) Stabilized $256{\\times}256$ + Pixel Masks\nBlue: 12 AU Kin | Pink: 7 Vasc (No Eyelids)")
        fw1.savefig(args.out_granular_dir / "fig_w1_landmarks_masks.pdf", bbox_inches="tight", pad_inches=0.14, dpi=300)
        plt.close(fw1)

        # w2: Dense Optical Flow + Large 8x8 Eyebrow Pixel Grid
        fw2, aw2 = plt.subplots(1, 2, figsize=(9.2, 4.1), constrained_layout=True)
        y0, y1, x0, x1 = 45, 165, 50, 206
        aw2[0].imshow(aligned[apex_local, y0:y1, x0:x1])
        step = 8
        yy, xx = np.mgrid[y0:y1:step, x0:x1:step]
        uu = flow_disp_curr[y0:y1:step, x0:x1:step, 0]
        vv = flow_disp_curr[y0:y1:step, x0:x1:step, 1]
        aw2[0].quiver(xx - x0, yy - y0, uu, -vv, color="#00FFAA", scale=5.5, width=0.005)
        _set_bottom_caption(aw2[0], "(a) Dense Farneback Optical Flow $(u,v)$\nStride $k{=}2$ ($\\Delta t{=}20\\text{ ms}$ @ $100\\text{ fps}$)")

        zy, zx = 88, 92
        patch_gray = g_curr[zy : zy + 8, zx : zx + 8]
        patch_fro = strain_tensor[zy : zy + 8, zx : zx + 8, 3]
        aw2[1].imshow(patch_fro, cmap="inferno")
        f_thresh = 0.65 * float(patch_fro.max())
        for r in range(8):
            for c in range(8):
                txt_col = "black" if patch_fro[r, c] > f_thresh else "white"
                aw2[1].text(
                    c,
                    r,
                    f"{patch_gray[r, c]}\n{patch_fro[r, c]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=txt_col,
                )
        _set_bottom_caption(aw2[1], "(b) $8{\\times}8$ Brow Pixel Grid\nTop: Gray $I(x,y)$ | Bot: $\\|\\dot{\\varepsilon}\\|_F$ ($\\mathrm{s}^{-1}$)", keep_spines=True)
        fw2.savefig(args.out_granular_dir / "fig_w2_flow_grid.pdf", bbox_inches="tight", dpi=300)
        plt.close(fw2)

        # w12: Joined 4-panel Pixel Extraction Pipeline (Landmarks + ROI Masks + Optical Flow + 8x8 Grid)
        fw12, aw12 = plt.subplots(2, 2, figsize=(9.2, 7.5), constrained_layout=True)
        _draw_step1_panels([aw12[0, 0], aw12[0, 1], aw12[1, 0], aw12[1, 1]], grid_fontsize=8.2)
        for text_obj in aw12[1, 1].texts:
            text_obj.set_fontweight("bold")
        fw12.savefig(args.out_granular_dir / "fig_w12_pixel_pipeline.pdf", bbox_inches="tight", dpi=300)
        plt.close(fw12)

        # w3: Horizontal & Vertical Strain Rates
        fw3, aw3 = plt.subplots(1, 2, figsize=(9.0, 3.9), constrained_layout=True)
        for col, (ch_idx, title) in enumerate(
            [
                (0, "(a) Horizontal Strain Rate $\\dot{\\varepsilon}_{xx}=\\partial \\dot{u}/\\partial x$"),
                (1, "(b) Vertical Strain Rate $\\dot{\\varepsilon}_{yy}=\\partial \\dot{v}/\\partial y$"),
            ]
        ):
            arr = strain_tensor[:, :, ch_idx]
            lim = max(float(np.percentile(np.abs(arr), 98.5)), 1e-2)
            im = aw3[col].imshow(arr, cmap="coolwarm", vmin=-lim, vmax=lim)
            fw3.colorbar(im, ax=aw3[col], fraction=0.046, pad=0.03)
            _set_bottom_caption(aw3[col], title)
        fw3.savefig(args.out_granular_dir / "fig_w3_strain_normal.pdf", bbox_inches="tight", dpi=300)
        plt.close(fw3)

        # w4: Shear Strain Rate & Frobenius Strain Norm
        fw4, aw4 = plt.subplots(1, 2, figsize=(9.0, 3.9), constrained_layout=True)
        arr_xy = strain_tensor[:, :, 2]
        lim_xy = max(float(np.percentile(np.abs(arr_xy), 98.5)), 1e-2)
        im_xy = aw4[0].imshow(arr_xy, cmap="coolwarm", vmin=-lim_xy, vmax=lim_xy)
        fw4.colorbar(im_xy, ax=aw4[0], fraction=0.046, pad=0.03)
        _set_bottom_caption(aw4[0], "(a) Shear Strain Rate $\\dot{\\varepsilon}_{xy}=\\frac{1}{2}(\\partial \\dot{u}/\\partial y + \\partial \\dot{v}/\\partial x)$")

        arr_fro = strain_tensor[:, :, 3]
        vmax_fro = max(float(np.percentile(arr_fro, 99.0)), 1e-2)
        im_fro = aw4[1].imshow(arr_fro, cmap="inferno", vmin=0.0, vmax=vmax_fro)
        fw4.colorbar(im_fro, ax=aw4[1], fraction=0.046, pad=0.03)
        _set_bottom_caption(aw4[1], "(b) Frobenius Strain Norm $\\|\\dot{\\varepsilon}\\|_F$ ($\\mathrm{s}^{-1}$)")
        fw4.savefig(args.out_granular_dir / "fig_w4_strain_shear_norm.pdf", bbox_inches="tight", dpi=300)
        plt.close(fw4)

        # w5: Single wide POS figure (readable in 1 column!)
        frames_x = np.arange(win_start, win_end)
        fw5, axw5 = plt.subplots(1, 1, figsize=(6.8, 3.1), constrained_layout=True)
        axw5.axvspan(onset, offset, color="#009E73", alpha=0.15, label="GT Surprise ME [348..380]")
        for ch, lbl, col in [(0, "R mean", "#D55E00"), (1, "G mean", "#009E73"), (2, "B mean", "#0072B2")]:
            norm_c = rgb_ts[:, ch] / max(rgb_ts[:, ch].mean(), 1e-6) - 1.0
            axw5.plot(frames_x, norm_c * 100.0, lw=1.1, alpha=0.78, color=col, label=f"$\\tilde{{c}}_{lbl[0]}$ (%)")
        axw5.plot(frames_x, pos_bp / max(np.std(pos_bp), 1e-6), lw=1.8, color="#882255", label="POS Bandpass BVP (z)")
        axw5.axvline(apex, color="#000000", ls="--", lw=1.2)
        y_lo, y_hi = axw5.get_ylim()
        axw5.set_ylim(y_lo, max(y_hi * 1.28, 16.5))
        axw5.set_xlabel(f"Frame Index (100 fps)\n(a) Real Vascular ROI ({cheek_key}) Normalized Pixels $\\to$ POS BVP", labelpad=5)
        axw5.set_ylabel("Norm. Amplitude")
        axw5.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)
        fw5.savefig(args.out_granular_dir / "fig_w5_pos_signal.pdf", bbox_inches="tight", dpi=300)
        plt.close(fw5)

        # w6: Single wide Dual-Stream Bi-Mamba Input figure
        fw6, axw6 = plt.subplots(1, 1, figsize=(6.8, 3.1), constrained_layout=True)
        axw6.axvspan(onset, offset, color="#009E73", alpha=0.15, label="GT ME [348..380]")
        kin_z = (x_kin.mean(axis=1) - x_kin.mean(axis=1).mean()) / max(x_kin.mean(axis=1).std(), 1e-6)
        phys_z = (x_phys[:, 1:28:4].mean(axis=1) - x_phys[:, 1:28:4].mean()) / max(x_phys[:, 1:28:4].std(), 1e-6)
        axw6.plot(frames_x, kin_z, color="#0072B2", lw=1.4, label="12-AU Cauchy Strain $X_{\\mathrm{kin}}$ (z)")
        axw6.plot(frames_x, phys_z, color="#CC79A7", lw=1.5, label="7-ROI Pulse Envelope $X_{\\mathrm{phys}}$ (z)")
        axw6.axvline(apex, color="#000000", ls="--", lw=1.2, label="Apex Frame 364")
        yj_lo, yj_hi = axw6.get_ylim()
        axw6.set_ylim(yj_lo, max(yj_hi * 1.25, 7.8))
        axw6.set_xlabel("Frame Index (100 fps)\n(b) Pooled Dual-Stream Tensors Driving Autonomic Bi-Mamba SSM", labelpad=5)
        axw6.set_ylabel("Standardized Magnitude (z)")
        axw6.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)
        fw6.savefig(args.out_granular_dir / "fig_w6_dual_ssm.pdf", bbox_inches="tight", dpi=300)
        plt.close(fw6)

        print(f"Saved 6 granular ultra-clear pixel figures -> {args.out_granular_dir}")
        return

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
        }
    )

    if args.out_split_dir is not None:
        args.out_split_dir.mkdir(parents=True, exist_ok=True)
        # Step 1 figure: stabilization, ROI masks, flow vectors, zoomed 8x8 pixel grid
        f1, ax1 = plt.subplots(1, 4, figsize=(12.8, 3.2), constrained_layout=True)
        _draw_step1_panels(list(ax1), grid_fontsize=6.4)
        p1 = args.out_split_dir / "fig_step1_spatial.pdf"
        f1.savefig(p1, bbox_inches="tight", dpi=300)
        plt.close(f1)

        # Step 2 figure: 4 pixel-level Cauchy strain channels
        f2, ax2 = plt.subplots(1, 4, figsize=(12.8, 2.9), constrained_layout=True)
        _draw_step2_panels(f2, list(ax2), ("a", "b", "c", "d"))
        p2 = args.out_split_dir / "fig_step2_strain.pdf"
        f2.savefig(p2, bbox_inches="tight", dpi=300)
        plt.close(f2)

        # Step 3 figure: Vascular RGB->POS and pooled dual-stream temporal signals
        f3, ax3 = plt.subplots(1, 2, figsize=(12.0, 3.3), constrained_layout=True)
        _draw_step3_panels(ax3[0], ax3[1], letter_l="a", letter_r="b", leg_fs=7.5)
        p3 = args.out_split_dir / "fig_step3_vascular_ssm.pdf"
        f3.savefig(p3, bbox_inches="tight", dpi=300)
        plt.close(f3)
        print(f"Saved 3 split pixel-walkthrough figures -> {args.out_split_dir}")
        return

    # Combined single-figure fallback
    fig = plt.figure(figsize=(13.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 0.95])
    _draw_step1_panels([fig.add_subplot(gs[0, i]) for i in range(4)], grid_fontsize=5.2)
    _draw_step2_panels(fig, [fig.add_subplot(gs[1, i]) for i in range(4)], ("e", "f", "g", "h"))
    _draw_step3_panels(fig.add_subplot(gs[2, :2]), fig.add_subplot(gs[2, 2:]), letter_l="i", letter_r="j", leg_fs=6.5)

    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved pixel-level walkthrough figure -> {args.out_fig}")


if __name__ == "__main__":
    main()
