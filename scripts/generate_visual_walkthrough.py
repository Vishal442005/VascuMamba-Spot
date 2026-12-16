"""Generate a visual step-by-step architecture walkthrough video & storyboard using real consented SMIC Subject 01."""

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

from vascumamba_spot.models import VascuMambaConfig, VascuMambaSpot
from vascumamba_spot.preprocessing.landmarks import FaceLandmarkStabilizer
from vascumamba_spot.preprocessing.optical_strain import (
    compute_cauchy_strain_tensor,
    compute_farneback_flow,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create step-by-step real-data visual walkthrough video & figure.")
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("/media/jarvis/01DB55B559EC9500/ME_Datasets/SMIC/SMIC_E_Long/SMIC_crop/SMIC_crop/s01/s01_01"),
    )
    parser.add_argument("--cache", type=Path, default=Path("cache/smic_e_long.h5"))
    parser.add_argument("--video-id", type=str, default="smic_e_long_s01_01")
    parser.add_argument("--out-video", type=Path, default=Path("outputs/demo/vascumamba_step_by_step_s01.mp4"))
    parser.add_argument("--out-fig", type=Path, default=Path("outputs/demo/vascumamba_architecture_real_s01.png"))
    args = parser.parse_args()

    torch.set_num_threads(2)

    # 1. Load real consented Subject 01 frames (window 240..500 around onset=348, apex=364, offset=380)
    win_start, win_end = 240, 500
    onset, apex, offset = 348, 364, 380
    img_paths = sorted(p for p in args.video_dir.iterdir() if p.suffix.lower() in {".bmp", ".png", ".jpg"})
    raw_frames = np.stack(
        [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in img_paths[win_start:win_end]],
        axis=0,
    )
    t_len = len(raw_frames)

    # 2. Landmark detection, rigid stabilization & ROI masks
    stabilizer = FaceLandmarkStabilizer(target_size=256)
    landmarks = stabilizer.detect_sequence_landmarks(raw_frames)
    aligned, kin_masks, vasc_masks = stabilizer.stabilize_frames(raw_frames, landmarks=landmarks)

    # 3. Compute pixel-wise Cauchy optical strain magnitude heatmap for visualization (stride k=2 at 100fps)
    fps = 100.0
    k = 2
    dt = k / fps
    strain_maps = np.zeros((t_len, 256, 256), dtype=np.float32)
    prev_vel = np.zeros((256, 256, 2), dtype=np.float32)
    for t in range(k, t_len):
        g0 = cv2.cvtColor(aligned[t - k], cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(aligned[t], cv2.COLOR_RGB2GRAY)
        flow_vel = compute_farneback_flow(g0, g1) / dt
        tensor = compute_cauchy_strain_tensor(flow_vel, prev_vel, dt_sec=dt)  # (256, 256, 6)
        prev_vel = flow_vel
        strain_maps[t] = tensor[:, :, 3]  # Frobenius norm ||eps||_F

    # 4. Load cached x_kin, x_phys and run VascuMambaSpot forward pass
    with h5py.File(args.cache, "r") as h5f:
        x_kin_full = h5f[args.video_id]["x_kin"][:]
        x_phys_full = h5f[args.video_id]["x_phys"][:]

    x_kin = x_kin_full[win_start:win_end]
    x_phys = x_phys_full[win_start:win_end]

    model = VascuMambaSpot(VascuMambaConfig(num_classes=3, d_model=64, num_layers=2)).eval()
    with torch.no_grad():
        out = model(
            torch.from_numpy(x_kin).unsqueeze(0),
            torch.from_numpy(x_phys).unsqueeze(0),
            has_rgb=torch.tensor([1.0]),
            dt_frame=torch.tensor([1.0 / fps]),
        )
    gate = out["gate_mean"].squeeze(0).numpy()
    apex_prob = out["apex_prob"].squeeze(0).numpy()

    kin_curve = x_kin.mean(axis=1)
    rppg_bvp = x_phys[:, 0:28:4].mean(axis=1)
    rppg_env = x_phys[:, 1:28:4].mean(axis=1)

    # Precompute ROI overlay image on aligned apex frame
    apex_local = apex - win_start
    roi_vis = aligned[apex_local].copy().astype(np.float32)
    kin_union = np.zeros((256, 256), dtype=bool)
    for m in kin_masks.values():
        kin_union |= m > 0
    vasc_union = np.zeros((256, 256), dtype=bool)
    for m in vasc_masks.values():
        vasc_union |= m > 0
    roi_vis[kin_union] = 0.65 * roi_vis[kin_union] + 0.35 * np.array([30, 144, 255])
    roi_vis[vasc_union] = 0.60 * roi_vis[vasc_union] + 0.40 * np.array([220, 40, 160])
    roi_vis_u8 = np.clip(roi_vis, 0, 255).astype(np.uint8)

    # Landmark overlay helper
    def draw_landmarks(frame: np.ndarray, lms: np.ndarray) -> np.ndarray:
        out_img = frame.copy()
        for pt in lms[::3]:
            cv2.circle(out_img, (int(round(pt[0])), int(round(pt[1]))), 1, (0, 255, 180), -1)
        return out_img

    # Strain heatmap overlay helper
    s_vmax = max(float(np.percentile(strain_maps, 99)), 1e-3)

    def render_frame_figure(idx: int) -> np.ndarray:
        fig = plt.figure(figsize=(14.4, 8.1), dpi=100, facecolor="#0F172A")
        gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 0.9, 0.9], hspace=0.38, wspace=0.22)

        abs_f = win_start + idx
        is_me = onset <= abs_f <= offset
        status = "MICRO-EXPRESSION (SURPRISE)" if is_me else "Neutral / Baseline"
        status_col = "#10B981" if is_me else "#94A3B8"
        fig.suptitle(
            f"VascuMamba-Spot End-to-End Walkthrough (Real SMIC-E-long Subject 01)  |  Frame {abs_f} ({abs_f / fps:.2f}s)  |  {status}",
            color=status_col,
            fontsize=13,
            fontweight="bold",
            y=0.97,
        )

        # Row 0: 4 visual panels
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(draw_landmarks(raw_frames[idx], landmarks[idx]))
        ax0.set_title("1. Raw Frame + 478 Landmarks\nRigid Stabilization", color="white", fontsize=9.5)
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[0, 1])
        ax1.imshow(roi_vis_u8 if idx == apex_local else aligned[idx])
        if idx != apex_local:
            ov = aligned[idx].copy().astype(np.float32)
            ov[kin_union] = 0.68 * ov[kin_union] + 0.32 * np.array([30, 144, 255])
            ov[vasc_union] = 0.62 * ov[vasc_union] + 0.38 * np.array([220, 40, 160])
            ax1.imshow(np.clip(ov, 0, 255).astype(np.uint8))
        ax1.set_title("2. Dual-Stream ROIs\nBlue: 12 AU Kin | Pink: 7 Vasc", color="white", fontsize=9.5)
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[0, 2])
        ax2.imshow(aligned[idx])
        ax2.imshow(strain_maps[idx], cmap="inferno", alpha=0.55, vmin=0.0, vmax=s_vmax)
        ax2.set_title(r"3. Stream A: Optical Strain $\|\dot{\varepsilon}\|_F$" + f"\n(k={k}, dt={dt*1000:.0f}ms)", color="white", fontsize=9.5)
        ax2.axis("off")

        ax3 = fig.add_subplot(gs[0, 3])
        ax3.set_facecolor("#1E293B")
        ax3.axis("off")
        eq_text = (
            "4-6. Neuro-Vascular Gated SSM\n\n"
            r"POS: $p(t) = S_1 + \frac{\sigma(S_1)}{\sigma(S_2)} S_2$" + "\n"
            r"MNC: $X_{\mathrm{phys}} \leftarrow X_{\mathrm{phys}} - W_{\mathrm{mnc}} X_{\mathrm{kin}}$" + "\n"
            r"Gate: $g_t^{\mathrm{aut}} = \sigma(W_g x_t^{\mathrm{phys}} + b_g)$" + "\n"
            r"Step: $\Delta_t = \frac{\Delta t_f}{0.02} g_t^{\mathrm{eff}} \odot \tilde{\Delta}_t$" + "\n"
            r"ZOH: $h_t = e^{\Delta_t A} h_{t-1} + \bar{B}_t u_t$" + "\n\n"
            f"Current Gate g_t = {gate[idx]:.3f}\n"
            f"Apex Prob p_t  = {apex_prob[idx]:.3f}"
        )
        ax3.text(0.05, 0.92, eq_text, va="top", color="#E2E8F0", fontsize=8.5, family="monospace")

        frames_x = np.arange(win_start, win_end)

        # Row 1: Stream A & Stream B curves
        ax_k = fig.add_subplot(gs[1, :2], facecolor="#1E293B")
        ax_k.axvspan(onset, offset, color="#10B981", alpha=0.20, label="GT Surprise ME [348..380]")
        ax_k.plot(frames_x, kin_curve, color="#38BDF8", lw=1.4)
        ax_k.axvline(abs_f, color="#FACC15", lw=1.6)
        ax_k.set_title("Stream A: 12-AU Cauchy Optical Strain (X_kin, 144-d)", color="white", fontsize=9.5)
        ax_k.tick_params(colors="#CBD5E1", labelsize=8)
        ax_k.legend(loc="upper right", fontsize=7.5, frameon=False, labelcolor="white")

        ax_p = fig.add_subplot(gs[1, 2:], facecolor="#1E293B")
        ax_p.axvspan(onset, offset, color="#10B981", alpha=0.20)
        ax_p.plot(frames_x, rppg_bvp, color="#F472B6", lw=1.2, label="POS BVP")
        ax_p.plot(frames_x, rppg_env, color="#A78BFA", lw=1.2, label="Pulse Envelope")
        ax_p.axvline(abs_f, color="#FACC15", lw=1.6)
        ax_p.set_title("Stream B: 7-ROI POS rPPG + MNCFilter (X_phys, 36-d)", color="white", fontsize=9.5)
        ax_p.tick_params(colors="#CBD5E1", labelsize=8)
        ax_p.legend(loc="upper right", fontsize=7.5, frameon=False, labelcolor="white")

        # Row 2: Autonomic Gate & Apex Probability
        ax_g = fig.add_subplot(gs[2, :2], facecolor="#1E293B")
        ax_g.axvspan(onset, offset, color="#10B981", alpha=0.20)
        ax_g.plot(frames_x, gate, color="#34D399", lw=1.5)
        ax_g.axvline(abs_f, color="#FACC15", lw=1.6)
        ax_g.set_ylim(-0.05, 1.05)
        ax_g.set_xlabel("Frame Index (100 fps)", color="#CBD5E1", fontsize=8.5)
        ax_g.set_title(r"Stage 5: Autonomic Arousal Gate $g_t^{\mathrm{eff}}$", color="white", fontsize=9.5)
        ax_g.tick_params(colors="#CBD5E1", labelsize=8)

        ax_a = fig.add_subplot(gs[2, 2:], facecolor="#1E293B")
        ax_a.axvspan(onset, offset, color="#10B981", alpha=0.20)
        ax_a.plot(frames_x, apex_prob, color="#FB923C", lw=1.5)
        ax_a.axvline(abs_f, color="#FACC15", lw=1.6)
        ax_a.set_ylim(-0.05, 1.05)
        ax_a.set_xlabel("Frame Index (100 fps)", color="#CBD5E1", fontsize=8.5)
        ax_a.set_title(r"Stage 6: Bi-Mamba Spotting Head Apex Prob $\hat{p}_t$", color="white", fontsize=9.5)
        ax_a.tick_params(colors="#CBD5E1", labelsize=8)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        return buf

    # Save static high-res storyboard at real apex frame (364)
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    apex_img = render_frame_figure(apex_local)
    cv2.imwrite(str(args.out_fig), cv2.cvtColor(apex_img, cv2.COLOR_RGB2BGR))
    print(f"Saved static architecture storyboard -> {args.out_fig}")

    # Render step-by-step animated MP4 video (every 2nd frame -> 130 frames @ 12 fps = ~11s smooth walkthrough)
    args.out_video.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = apex_img.shape
    writer = cv2.VideoWriter(str(args.out_video), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (w, h))
    for idx in range(0, t_len, 2):
        rgb = render_frame_figure(idx)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"Saved step-by-step walkthrough video -> {args.out_video}")


if __name__ == "__main__":
    main()
