"""Generate 4 sleek visual IEEE figures matching the visual grammar of the 4 reference diagrams.

Style targets (minimal text, visual tensor grids, real face thumbnails, clean circuit blocks):
  1. fig_v2_1_framework_multipanel: Multi-panel architecture (a) Overview + (b) MNC/Gate + (c) Bi-SSM/Heads
  2. fig_v2_2_tensor_gating_mechanism: 3D isometric stacked tensor grids for Dual ROI & Multiplicative Gate
  3. fig_v2_3_dual_stream_overview: Clean dual-track schematic with Stage Bi-SSM blocks & operator legend
  4. fig_v2_4_bi_ssm_circuit: Sleek horizontal circuit diagram with vertical LN/DWConv/Triton-SSM/FFN bars

All face thumbnails, strain maps, and ROI masks are strictly loaded from consented Subject 01 SMIC-E-long.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

from vascumamba_spot.preprocessing.landmarks import FaceLandmarkStabilizer  # noqa: E402
from vascumamba_spot.preprocessing.optical_strain import (  # noqa: E402
    compute_cauchy_strain_tensor,
    compute_farneback_flow,
)

ROOT = Path(__file__).resolve().parent.parent


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _load_s01_visuals() -> dict:
    """Load real consented Subject 01 RGB frames, ROI overlay, and Frobenius optical strain."""
    base = Path("/media/jarvis/01DB55B559EC9500/ME_Datasets/SMIC/SMIC_E_Long/SMIC_crop/SMIC_crop/s01")
    d01 = base / "s01_01"
    paths = sorted(p for p in d01.iterdir() if p.suffix.lower() in {".bmp", ".png", ".jpg"})
    w0, w1 = 330, 390
    raw = np.stack([cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths[w0:w1]], axis=0)

    stab = FaceLandmarkStabilizer(target_size=256)
    lms = stab.detect_sequence_landmarks(raw)
    aligned, kin_masks, vasc_masks = stab.stabilize_frames(raw, landmarks=lms)

    fps, k = 100.0, 2
    dt = k / fps
    # Frame indices inside window: onset=348->18, mid=356->26, apex=364->34, offset=380->50
    gp = cv2.cvtColor(aligned[34 - 2 * k], cv2.COLOR_RGB2GRAY)
    gm = cv2.cvtColor(aligned[34 - k], cv2.COLOR_RGB2GRAY)
    gc = cv2.cvtColor(aligned[34], cv2.COLOR_RGB2GRAY)
    flow_c = compute_farneback_flow(gm, gc)
    flow_p = compute_farneback_flow(gp, gm)
    strain = compute_cauchy_strain_tensor(flow_c / dt, flow_p / dt, dt_sec=dt)

    # HSV flow visualization (clean colorful motion map like AMMSM OF_ori)
    mag, ang = cv2.cartToPolar(flow_c[..., 0], flow_c[..., 1])
    hsv = np.zeros((256, 256, 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 220
    hsv[..., 2] = np.clip(mag / (np.percentile(mag, 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # ROI overlay face
    ov = aligned[34].astype(np.float32).copy()
    km = np.zeros((256, 256), dtype=bool)
    vm = np.zeros((256, 256), dtype=bool)
    for m in kin_masks.values():
        km |= m > 0
    for m in vasc_masks.values():
        vm |= m > 0
    ov[km] = 0.58 * ov[km] + 0.42 * np.array([45, 130, 225])
    ov[vm] = 0.58 * ov[vm] + 0.42 * np.array([225, 70, 145])
    ov = np.clip(ov, 0, 255).astype(np.uint8)

    with h5py.File(ROOT / "cache" / "smic_e_long.h5", "r") as h5f:
        xk = h5f["smic_e_long_s01_01"]["x_kin"][240:500]
        xp = h5f["smic_e_long_s01_01"]["x_phys"][240:500]

    return {
        "onset": aligned[18],
        "mid": aligned[26],
        "apex": aligned[34],
        "offset": aligned[50],
        "roi_face": ov,
        "flow_rgb": flow_rgb,
        "strain_norm": strain[:, :, 3],
        "strain_gated": strain[:, :, 3] * (km.astype(np.float32) * 0.95 + 0.15),
        "xk": xk,
        "xp": xp,
        "kin_mask": km,
    }


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str = "",
    fc: str = "#FFF2CC",
    ec: str = "#B7950B",
    lw: float = 0.9,
    fs: float = 6.8,
    bold: bool = False,
    tc: str = "#111111",
    rad: float = 0.015,
    rot: float = 0.0,
    ls: str = "-",
    z: float = 3,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.002,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
    )
    if label:
        ax.text(
            x + w / 2.0, y + h / 2.0, label,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=tc, rotation=rot, zorder=z + 1,
        )


def _trapezoid(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    narrow_right: bool = True,
    shrink: float = 0.18,
    label: str = "",
    fc: str = "#B8E6DF",
    ec: str = "#45A29E",
    lw: float = 0.9,
    fs: float = 7.0,
    bold: bool = True,
) -> None:
    dy = h * shrink
    if narrow_right:
        pts = [(x, y), (x + w, y + dy), (x + w, y + h - dy), (x, y + h)]
    else:
        pts = [(x, y + dy), (x + w, y), (x + w, y + h), (x, y + h - dy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
    if label:
        ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#111111", zorder=4)


def _arr(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], col: str = "#111111", lw: float = 1.15, ls: str = "-", rad: float = 0.0, ms: float = 8.0, z: float = 5) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=ms,
            linewidth=lw, linestyle=ls, color=col,
            connectionstyle=f"arc3,rad={rad}", zorder=z,
        )
    )


def _op_circle(ax: plt.Axes, cx: float, cy: float, sym: str, r: float = 0.017, fc: str = "#FFFFFF", ec: str = "#111111", fs: float = 8.5) -> None:
    fig = ax.get_figure()
    fw, fh = fig.get_size_inches()
    pos = ax.get_position()
    ax_w = fw * pos.width
    ax_h = fh * pos.height
    rx = r * (ax_h / max(ax_w, 1e-6))
    ax.add_patch(Ellipse((cx, cy), width=2.0 * rx, height=2.0 * r, facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=6))
    ax.text(cx, cy - 0.001, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=ec, zorder=7)


def _draw_feature_grid(ax: plt.Axes, x0: float, y0: float, w: float, h: float, rows: int, cols: int, colors: np.ndarray, alpha: float = 1.0, ec: str = "#FFFFFF", lw: float = 0.45, z: float = 3) -> None:
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(
                Polygon(
                    [
                        (x0 + c * cw, y0 + r * ch),
                        (x0 + (c + 1) * cw, y0 + r * ch),
                        (x0 + (c + 1) * cw, y0 + (r + 1) * ch),
                        (x0 + c * cw, y0 + (r + 1) * ch),
                    ],
                    closed=True,
                    facecolor=colors[r, c],
                    edgecolor=ec,
                    linewidth=lw,
                    alpha=alpha,
                    zorder=z,
                )
            )


def _draw_isometric_stack(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    dx: float,
    dy: float,
    n_slices: int,
    rows: int,
    cols: int,
    cmap_name: str = "YlGnBu",
    seed: int = 0,
    highlight_rc: tuple[int, int] | None = None,
    sparse_white: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    cmap = plt.get_cmap(cmap_name)
    for s in range(n_slices - 1, -1, -1):
        ox = x0 + s * dx
        oy = y0 + s * dy
        if sparse_white:
            vals = rng.uniform(0.05, 0.25, size=(rows, cols))
            if highlight_rc is not None:
                rr, cc = highlight_rc
                vals[max(0, rr - 1) : rr + 2, max(0, cc - 1) : cc + 2] = rng.uniform(0.35, 0.72, size=(min(rows, rr + 2) - max(0, rr - 1), min(cols, cc + 2) - max(0, cc - 1)))
        else:
            vals = np.outer(np.linspace(0.75, 0.25, rows), np.linspace(0.35, 0.80, cols)) + rng.uniform(-0.12, 0.15, size=(rows, cols))
        col_grid = cmap(np.clip(vals, 0.05, 0.92))
        _draw_feature_grid(ax, ox, oy, w, h, rows, cols, col_grid, ec="#2C3E50" if sparse_white else "#FFFFFF", lw=0.45, z=3 + (n_slices - s))
        if highlight_rc is not None:
            rr, cc = highlight_rc
            cw, ch = w / cols, h / rows
            ax.add_patch(
                Polygon(
                    [(ox + cc * cw, oy + rr * ch), (ox + (cc + 1) * cw, oy + rr * ch), (ox + (cc + 1) * cw, oy + (rr + 1) * ch), (ox + cc * cw, oy + (rr + 1) * ch)],
                    closed=True, facecolor="none", edgecolor="#922B21", linewidth=1.1, zorder=10 + (n_slices - s),
                )
            )


def _tilted_img_card(fig: plt.Figure, ax: plt.Axes, cx: float, cy: float, iw: float, ih: float, img: np.ndarray, ec: str = "#2C3E50") -> None:
    """Place a crisp framed thumbnail image cleanly in axis normalized coordinates."""
    pos = ax.get_position()
    iax = fig.add_axes([pos.x0 + (cx - iw / 2) * pos.width, pos.y0 + (cy - ih / 2) * pos.height, iw * pos.width, ih * pos.height])
    iax.imshow(img)
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_edgecolor(ec)
        sp.set_linewidth(0.85)


# ==============================================================================
# FIGURE 1: Multi-Panel Framework Diagram (Style of Attached Image 1 / Ra-ICL)
# ==============================================================================
def make_v2_fig1_framework(vis: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(7.16, 4.35), dpi=300)
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer containers matching Image 1: top full panel (a), bottom-left (b), bottom-right (c)
    ax.add_patch(FancyBboxPatch((0.02, 0.43), 0.96, 0.54, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#FAFAFA", edgecolor="#AEB6BF", ls="--", lw=0.8, zorder=0))
    ax.text(0.50, 0.945, "(a) Continuous Neuro-Vascular VascuMamba-Spot Framework", ha="center", va="center", fontsize=8.0, fontweight="bold")

    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.36, 0.38, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#FFFBF5", edgecolor="#D5C4A1", ls="--", lw=0.8, zorder=0))
    ax.text(0.20, 0.375, "(b) MNCFilter & Autonomic Gate", ha="center", va="center", fontsize=7.6, fontweight="bold")

    ax.add_patch(FancyBboxPatch((0.40, 0.02), 0.58, 0.38, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#F4F7FC", edgecolor="#B8C9E8", ls="--", lw=0.8, zorder=0))
    ax.text(0.69, 0.375, "(c) Autonomic Bi-Mamba & Alignment", ha="center", va="center", fontsize=7.6, fontweight="bold")

    # --- Panel (a): Top Framework ---
    # Left green container: Dual Physics Extraction from video frames
    ax.add_patch(FancyBboxPatch((0.035, 0.455), 0.25, 0.455, boxstyle="round,pad=0.003,rounding_size=0.012", facecolor="#F1F8F5", edgecolor="#A3C9B8", ls="--", lw=0.8, zorder=1))
    ax.text(0.16, 0.89, "Dual Physics Extraction", ha="center", va="center", fontsize=6.8, fontweight="bold")

    # Frame stack thumbnails
    _rbox(ax, 0.05, 0.725, 0.22, 0.148, "", fc="#E0F0E8", ec="#8BB8A3", ls="--", rad=0.01, z=1.5)
    for idx, (cx, img) in enumerate([(0.09, vis["onset"]), (0.14, vis["mid"]), (0.19, vis["apex"]), (0.23, vis["offset"])]):
        _tilted_img_card(fig, ax, cx, 0.808, 0.052, 0.092, img, ec="#1F618D" if idx == 2 else "#34495E")
    ax.text(0.088, 0.738, "Onset", ha="center", va="center", fontsize=5.6, fontweight="bold")
    ax.text(0.190, 0.738, "Apex", ha="center", va="center", fontsize=5.6, fontweight="bold")
    ax.text(0.232, 0.738, "Offset", ha="center", va="center", fontsize=5.6, fontweight="bold")

    # Farneback / POS vertical arrow
    _arr(ax, (0.13, 0.72), (0.13, 0.64), lw=1.2)
    ax.text(0.198, 0.68, "Cauchy Strain &\nPOS / BCG", ha="center", va="center", fontsize=5.7, fontweight="bold")

    # Bottom green container: extracted flow/strain + ROI maps
    _rbox(ax, 0.05, 0.47, 0.22, 0.165, "", fc="#E0F0E8", ec="#8BB8A3", ls="--", rad=0.01, z=1.5)
    _tilted_img_card(fig, ax, 0.100, 0.562, 0.064, 0.112, vis["roi_face"], ec="#2C3E50")
    _tilted_img_card(fig, ax, 0.212, 0.562, 0.064, 0.112, vis["flow_rgb"], ec="#2C3E50")
    ax.text(0.100, 0.486, "7-ROI / 12-AU", ha="center", va="center", fontsize=5.2, fontweight="bold")
    ax.text(0.212, 0.486, "Optical Strain", ha="center", va="center", fontsize=5.2, fontweight="bold")

    # Split to X_kin and X_phys tensors + TemporalStems (trapezoids like E_theta, E_xi in Image 1)
    _arr(ax, (0.285, 0.69), (0.335, 0.77), lw=1.15)
    _arr(ax, (0.285, 0.66), (0.335, 0.56), lw=1.15)
    _tilted_img_card(fig, ax, 0.36, 0.785, 0.058, 0.10, vis["strain_gated"], ec="#1F618D")
    ax.text(0.36, 0.855, r"$X_{\mathrm{kin}}$", ha="center", va="center", fontsize=7.0, fontweight="bold")
    _tilted_img_card(fig, ax, 0.36, 0.555, 0.058, 0.10, vis["roi_face"], ec="#B03A2E")
    ax.text(0.36, 0.485, r"$X_{\mathrm{phys}}$", ha="center", va="center", fontsize=7.0, fontweight="bold")

    # Trapezoid TemporalStems + MNC dashed arrow
    _trapezoid(ax, 0.425, 0.735, 0.078, 0.105, True, 0.22, r"$\mathrm{Stem}_k$", fc="#BCECE7", ec="#45A29E", fs=7.0)
    _trapezoid(ax, 0.425, 0.505, 0.078, 0.105, True, 0.22, r"$\mathrm{Stem}_p$", fc="#FADBD8", ec="#D98880", fs=7.0)
    _arr(ax, (0.392, 0.785), (0.423, 0.785), lw=1.1)
    _arr(ax, (0.392, 0.555), (0.423, 0.555), lw=1.1)
    _arr(ax, (0.464, 0.733), (0.464, 0.613), lw=1.1, ls="--", col="#4A235A")
    ax.text(0.420, 0.672, "MNCFilter", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#4A235A")

    # Hidden Feature Grids F_kin, F_phys
    rng = np.random.default_rng(7)
    g_k = plt.get_cmap("YlGnBu")(rng.uniform(0.25, 0.90, size=(6, 6)))
    g_p = plt.get_cmap("RdPu")(rng.uniform(0.20, 0.85, size=(6, 6)))
    _draw_feature_grid(ax, 0.532, 0.735, 0.065, 0.105, 6, 6, g_k)
    _draw_feature_grid(ax, 0.532, 0.505, 0.065, 0.105, 6, 6, g_p)
    ax.text(0.565, 0.862, r"$\mathbf{H}_{\mathrm{kin}}$", ha="center", va="center", fontsize=7.0, fontweight="bold")
    ax.text(0.565, 0.480, r"$\mathbf{H}_{\mathrm{phys}}$", ha="center", va="center", fontsize=7.0, fontweight="bold")
    _arr(ax, (0.504, 0.785), (0.530, 0.785), lw=1.1)
    _arr(ax, (0.504, 0.555), (0.530, 0.555), lw=1.1)

    # Compact Colored Pills matching Image 1 right-side of panel (a)
    _rbox(ax, 0.660, 0.625, 0.088, 0.095, "Spot & Cls\nHeads", fc="#FDEBD0", ec="#E67E22", fs=6.2, bold=True)
    _rbox(ax, 0.765, 0.625, 0.098, 0.095, "Autonomic\nGate (MNC)", fc="#FCF3CF", ec="#B7950B", fs=6.2, bold=True)
    _rbox(ax, 0.880, 0.625, 0.088, 0.095, "Bi-Mamba\nSSM Scan", fc="#EBF5FB", ec="#1B4F72", fs=6.2, bold=True)

    ax.plot([0.598, 0.704, 0.704], [0.785, 0.785, 0.722], color="#222222", lw=1.1)
    _arr(ax, (0.704, 0.74), (0.704, 0.720), lw=1.1)
    ax.plot([0.598, 0.814, 0.814], [0.785, 0.785, 0.722], color="#9A7D0A", lw=1.1)
    _arr(ax, (0.814, 0.74), (0.814, 0.720), lw=1.1, col="#9A7D0A")
    ax.plot([0.598, 0.785, 0.785], [0.555, 0.555, 0.622], color="#9A7D0A", lw=1.1)
    _arr(ax, (0.785, 0.60), (0.785, 0.625), lw=1.1, col="#9A7D0A")
    ax.plot([0.57, 0.924, 0.924], [0.875, 0.875, 0.722], color="#1B4F72", lw=1.05)
    _arr(ax, (0.924, 0.74), (0.924, 0.720), lw=1.05, col="#1B4F72")
    ax.plot([0.57, 0.924, 0.924], [0.460, 0.460, 0.622], color="#1B4F72", lw=1.05)
    _arr(ax, (0.924, 0.60), (0.924, 0.625), lw=1.05, col="#1B4F72")

    ax.text(0.715, 0.805, "Apex + DIoU", ha="center", va="center", fontsize=5.8, color="#A04000", fontweight="bold")
    ax.text(0.868, 0.892, "Cross-Modal Gated ZOH", ha="center", va="center", fontsize=5.8, color="#1B4F72", fontweight="bold")
    _arr(ax, (0.902, 0.598), (0.822, 0.598), lw=1.0)
    _arr(ax, (0.764, 0.598), (0.692, 0.598), lw=1.0)
    ax.text(0.862, 0.573, "Gated State", ha="center", va="center", fontsize=5.4, fontweight="bold")
    ax.text(0.728, 0.573, "Multi-Task", ha="center", va="center", fontsize=5.4, fontweight="bold")

    # --- Panel (b): Zoom MNCFilter & Autonomic Gate ---
    _draw_feature_grid(ax, 0.045, 0.23, 0.052, 0.088, 5, 5, g_k)
    ax.text(0.071, 0.333, r"$\mathbf{X}_{\mathrm{kin}}$", ha="center", va="center", fontsize=6.6, fontweight="bold")
    _draw_feature_grid(ax, 0.045, 0.055, 0.052, 0.088, 5, 5, g_p)
    ax.text(0.071, 0.038, r"$\mathbf{X}_{\mathrm{phys}}$", ha="center", va="center", fontsize=6.6, fontweight="bold")

    _rbox(ax, 0.130, 0.235, 0.068, 0.075, r"$\mathrm{DWConv}$", fc="#FDEBD0", ec="#D35400", fs=6.0, bold=True)
    _arr(ax, (0.098, 0.275), (0.128, 0.275), lw=1.05)
    _op_circle(ax, 0.164, 0.100, r"$-$", r=0.014, fc="#FADBD8", ec="#922B21")
    _arr(ax, (0.098, 0.100), (0.148, 0.100), lw=1.05)
    _arr(ax, (0.164, 0.233), (0.164, 0.116), lw=1.05, col="#922B21")

    _rbox(ax, 0.205, 0.065, 0.058, 0.072, r"$\mathrm{Gate}$" "\n" r"$\sigma(\cdot)$", fc="#FCF3CF", ec="#B7950B", fs=5.8, bold=True)
    _arr(ax, (0.180, 0.100), (0.203, 0.100), lw=1.05)

    # Gate bar / NIR floor icon
    g_bar = plt.get_cmap("viridis")(rng.uniform(0.15, 0.95, size=(5, 2)))
    _draw_feature_grid(ax, 0.285, 0.055, 0.025, 0.088, 5, 2, g_bar)
    ax.text(0.298, 0.036, r"$g_t^{\mathrm{eff}}$", ha="center", va="center", fontsize=6.5, fontweight="bold")
    _arr(ax, (0.264, 0.100), (0.283, 0.100), lw=1.05)

    _rbox(ax, 0.220, 0.232, 0.062, 0.072, r"$\Delta_t, B_t$", fc="#D6EAF8", ec="#1B4F72", fs=6.0, bold=True)
    _arr(ax, (0.199, 0.270), (0.218, 0.270), lw=1.05)
    _op_circle(ax, 0.305, 0.190, r"$\otimes$", r=0.017, fc="#FEF9E7", ec="#B7950B", fs=8.0)
    _arr(ax, (0.283, 0.260), (0.305, 0.210), lw=1.05)
    _arr(ax, (0.296, 0.105), (0.305, 0.171), lw=1.05, col="#B7950B")
    _rbox(ax, 0.312, 0.272, 0.056, 0.050, r"$\mathcal{L}_{\mathrm{spot}}$", fc="#FADBD8", ec="#922B21", fs=6.0, bold=True)
    _arr(ax, (0.315, 0.205), (0.335, 0.270), lw=1.0)

    # --- Panel (c): Zoom Bi-Mamba & Cross-Modal Alignment ---
    _draw_feature_grid(ax, 0.420, 0.225, 0.052, 0.085, 5, 5, g_k)
    ax.text(0.446, 0.324, r"$\mathbf{h}_{\mathrm{kin}}$", ha="center", va="center", fontsize=6.5, fontweight="bold")
    _draw_feature_grid(ax, 0.420, 0.050, 0.052, 0.085, 5, 5, g_p)
    ax.text(0.446, 0.033, r"$\mathbf{h}_{\mathrm{phys}}$", ha="center", va="center", fontsize=6.5, fontweight="bold")

    _rbox(ax, 0.505, 0.235, 0.095, 0.068, "Fwd Triton SSM", fc="#E8F8F5", ec="#117864", fs=5.8, bold=True)
    _rbox(ax, 0.505, 0.140, 0.095, 0.068, "Bwd Triton SSM", fc="#E8F8F5", ec="#117864", fs=5.8, bold=True)
    _rbox(ax, 0.505, 0.048, 0.095, 0.065, "Phys Projector", fc="#FDEBD0", ec="#D35400", fs=5.8, bold=True)
    _arr(ax, (0.474, 0.270), (0.503, 0.270), lw=1.0)
    _arr(ax, (0.474, 0.250), (0.503, 0.175), lw=1.0)
    _arr(ax, (0.474, 0.085), (0.503, 0.080), lw=1.0)

    # Isometric 3D state cubes (Fwd/Bwd & Phys)
    _draw_isometric_stack(ax, 0.630, 0.195, 0.042, 0.055, 0.008, 0.006, 3, 4, 4, "GnBu", seed=1)
    _draw_isometric_stack(ax, 0.630, 0.060, 0.042, 0.055, 0.008, 0.006, 3, 4, 4, "PuRd", seed=2)
    _arr(ax, (0.602, 0.265), (0.628, 0.235), lw=1.0)
    _arr(ax, (0.602, 0.175), (0.628, 0.215), lw=1.0)
    _arr(ax, (0.602, 0.080), (0.628, 0.088), lw=1.0)

    # Similarity & Losses matching Image 1 right end of (c)
    _op_circle(ax, 0.720, 0.225, r"$\odot$", r=0.014, fc="#FFFFFF", ec="#111111")
    ax.text(0.720, 0.255, "sim", ha="center", va="center", fontsize=6.0, fontweight="bold")
    _arr(ax, (0.688, 0.225), (0.704, 0.225), lw=1.0)

    _draw_isometric_stack(ax, 0.755, 0.200, 0.036, 0.048, 0.007, 0.005, 3, 4, 4, "Greens", seed=3)
    _arr(ax, (0.736, 0.225), (0.753, 0.225), lw=1.0)

    _rbox(ax, 0.825, 0.210, 0.065, 0.058, r"$\mathcal{L}_{\mathrm{DIoU}}$", fc="#FADBD8", ec="#922B21", fs=6.2, bold=True)
    _rbox(ax, 0.825, 0.065, 0.065, 0.058, r"$\mathcal{L}_{\mathrm{NCE}}$", fc="#FADBD8", ec="#922B21", fs=6.2, bold=True)
    _rbox(ax, 0.905, 0.140, 0.062, 0.058, r"$\mathcal{L}_{\mathrm{cls}}$", fc="#FADBD8", ec="#922B21", fs=6.2, bold=True)

    _arr(ax, (0.806, 0.238), (0.823, 0.238), lw=1.0)
    _arr(ax, (0.688, 0.094), (0.823, 0.094), lw=1.0)
    _arr(ax, (0.892, 0.238), (0.935, 0.200), lw=1.0)
    _arr(ax, (0.892, 0.094), (0.935, 0.138), lw=1.0)

    fig.savefig(out_dir / "fig_v2_1_framework_multipanel.pdf")
    fig.savefig(out_dir / "fig_v2_1_framework_multipanel.png", dpi=240)
    plt.close(fig)


# ==============================================================================
# FIGURE 2: 3D Tensor-Grid Interactions (Style of Attached Image 2 / Figs 4 & 5)
# ==============================================================================
def make_v2_2_tensor_gating(out_dir: Path) -> None:
    fig = plt.figure(figsize=(7.16, 2.55), dpi=300)
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.95])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle vertical divider between two subfigures matching Attached Image 2
    ax.plot([0.440, 0.440], [0.06, 0.94], color="#D5D8DC", ls="--", lw=0.8)

    # --- Left Part: 3D Tensor Construction (AU + ROI Projection) ---
    # 3D diagonal bar representing Arousal / Query Vector g_t^eff
    pts_vec = [(0.025, 0.17), (0.042, 0.17), (0.098, 0.47), (0.081, 0.47)]
    ax.add_patch(Polygon(pts_vec, closed=True, facecolor="#D1F2EB", edgecolor="#76D7C4", lw=0.8, zorder=4))
    ax.text(0.058, 0.085, "Autonomic Gate\n" r"$g_t^{\mathrm{eff}}$", ha="center", va="center", fontsize=5.8, fontweight="bold")

    # 3D Stacked Cauchy Strain Tensor F_kin (12 AUs x T)
    _draw_isometric_stack(ax, 0.148, 0.25, 0.102, 0.33, 0.022, 0.040, n_slices=3, rows=6, cols=6, cmap_name="YlGnBu", seed=11, highlight_rc=(5, 0))
    # Dimension annotations
    ax.text(0.136, 0.415, r"$T$", ha="center", va="center", fontsize=6.8, color="#922B21", style="italic", fontweight="bold")
    ax.text(0.199, 0.20, r"$M_{\mathrm{kin}}{=}12$", ha="center", va="center", fontsize=6.0, color="#922B21", fontweight="bold")
    ax.text(0.248, 0.73, r"$D$", ha="center", va="center", fontsize=6.8, color="#922B21", style="italic", fontweight="bold")
    ax.text(0.206, 0.085, "Kinematic Tensor\n" r"$\mathbf{H}_{\mathrm{kin}}$", ha="center", va="center", fontsize=5.8, fontweight="bold")

    # Curved multiplicative arrow
    _arr(ax, (0.088, 0.48), (0.192, 0.66), col="#111111", lw=1.0, rad=-0.42, ms=8.5)
    ax.text(0.112, 0.73, "Multiplicative\nZOH Scaling", ha="center", va="center", fontsize=5.9, style="italic", fontweight="bold")

    # Output 2D Sparse Gated Delta / B Map S_m
    _draw_isometric_stack(ax, 0.322, 0.28, 0.092, 0.30, 0.0, 0.0, n_slices=1, rows=6, cols=6, cmap_name="BuPu", seed=12, highlight_rc=(5, 0), sparse_white=True)
    _arr(ax, (0.285, 0.44), (0.318, 0.44), lw=1.15)
    ax.text(0.366, 0.21, r"$\Delta_t^{\mathrm{kin}} = \gamma_f g_t^{\mathrm{eff}} \tilde{\Delta}_t$", ha="center", va="center", fontsize=5.9, fontweight="bold")
    ax.text(0.366, 0.085, "Gated Step Tensor\n" r"$\Delta^{\mathrm{kin}}$", ha="center", va="center", fontsize=5.8, fontweight="bold")

    # --- Right Part: Cross-Spectral Bidirectional Tensor Alignment (Image 2 Fig 5 look) ---
    # Top row: Normalized Gated Weights P_fwd -> Dense Kinematic F -> Trajectory Embeddings z_kin
    _draw_isometric_stack(ax, 0.518, 0.57, 0.064, 0.22, 0.014, 0.025, n_slices=3, rows=5, cols=5, cmap_name="PuBu", seed=21, sparse_white=True, highlight_rc=(4, 0))
    ax.text(0.568, 0.515, r"Autonomic Maps $\mathbf{G}_{\mathrm{fwd}}$", ha="center", va="center", fontsize=5.5, fontweight="bold")

    _draw_isometric_stack(ax, 0.665, 0.57, 0.064, 0.22, 0.014, 0.025, n_slices=3, rows=5, cols=5, cmap_name="YlGnBu", seed=22, highlight_rc=(4, 0))
    ax.text(0.712, 0.515, r"ZOH Tensor $\mathbf{H}_{\mathrm{kin}}^{\rightarrow}$", ha="center", va="center", fontsize=5.5, fontweight="bold")

    _arr(ax, (0.614, 0.70), (0.660, 0.70), lw=1.0)
    ax.text(0.637, 0.735, "Gate", ha="center", va="center", fontsize=5.7, style="italic", fontweight="bold")

    # 3D Stacked Horizontal Bars (Embeddings z_kin)
    for bi in range(4):
        yy = 0.62 + bi * 0.036
        ax.add_patch(FancyBboxPatch((0.820 + bi * 0.008, yy), 0.130, 0.024, boxstyle="round,pad=0.001,rounding_size=0.005", facecolor="#A3E4D7", edgecolor="#45B39D", lw=0.7, zorder=4 + bi))
    ax.text(0.895, 0.815, r"$D$", ha="center", va="center", fontsize=6.4, color="#922B21", style="italic", fontweight="bold")
    ax.text(0.890, 0.885, r"Kinematic Apex Embeddings $z_{\mathrm{kin}}$", ha="center", va="center", fontsize=5.7, fontweight="bold")
    _arr(ax, (0.761, 0.70), (0.814, 0.70), lw=1.0)

    # Bottom row: Bwd / NIR Fallback P_bwd -> Physiological Stream -> Embeddings z_phys
    _draw_isometric_stack(ax, 0.518, 0.14, 0.064, 0.22, 0.014, 0.025, n_slices=3, rows=5, cols=5, cmap_name="BuGn", seed=23, sparse_white=True, highlight_rc=(4, 0))
    ax.text(0.568, 0.075, r"NIR-Floored $\mathbf{G}_{\mathrm{eff}}$", ha="center", va="center", fontsize=5.5, fontweight="bold")

    _draw_isometric_stack(ax, 0.665, 0.14, 0.064, 0.22, 0.014, 0.025, n_slices=3, rows=5, cols=5, cmap_name="YlGnBu", seed=24, highlight_rc=(4, 0))
    ax.text(0.712, 0.075, r"Vascular Stream $\mathbf{H}_{\mathrm{phys}}$", ha="center", va="center", fontsize=5.5, fontweight="bold")

    _arr(ax, (0.614, 0.27), (0.660, 0.27), lw=1.0)
    ax.text(0.637, 0.305, "Align", ha="center", va="center", fontsize=5.7, style="italic", fontweight="bold")

    for bi in range(4):
        yy = 0.19 + bi * 0.036
        ax.add_patch(FancyBboxPatch((0.820 + bi * 0.008, yy), 0.130, 0.024, boxstyle="round,pad=0.001,rounding_size=0.005", facecolor="#D98880", edgecolor="#922B21", lw=0.7, zorder=4 + bi))
    ax.text(0.890, 0.075, r"Autonomic Embeddings $z_{\mathrm{phys}}$", ha="center", va="center", fontsize=5.7, fontweight="bold")
    _arr(ax, (0.761, 0.27), (0.814, 0.27), lw=1.0)

    # Vertical bidirectional arrows (ZOH Alignment on left, InfoNCE Similarity on right)
    _arr(ax, (0.492, 0.71), (0.492, 0.26), col="#1F618D", lw=1.0)
    _arr(ax, (0.492, 0.26), (0.492, 0.71), col="#1F618D", lw=1.0)
    ax.text(0.464, 0.485, "ZOH\nMatch", ha="center", va="center", fontsize=5.5, color="#1F618D", style="italic", fontweight="bold")

    _arr(ax, (0.890, 0.59), (0.890, 0.37), col="#111111", lw=1.0)
    _arr(ax, (0.890, 0.37), (0.890, 0.59), col="#111111", lw=1.0)
    ax.text(0.935, 0.480, "InfoNCE\nCosine\nSimilarity", ha="center", va="center", fontsize=5.6, style="italic", fontweight="bold")

    fig.savefig(out_dir / "fig_v2_2_tensor_gating_mechanism.pdf")
    fig.savefig(out_dir / "fig_v2_2_tensor_gating_mechanism.png", dpi=240)
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Dual-Track Architecture + Stage Blocks (Style of Attached Image 3 / AMMSM Fig 2)
# ==============================================================================
def make_v2_3_dual_stream_overview(vis: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(7.16, 3.65), dpi=300)
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.97])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Dashed horizontal separator matching Image 3
    ax.plot([0.02, 0.98], [0.515, 0.515], color="#222222", ls="--", lw=1.2)
    ax.text(0.46, 0.538, "Dual Physics & Motion-Noise Cancellation Module", ha="center", va="center", fontsize=7.0, fontweight="bold", style="italic")
    ax.text(0.46, 0.490, "Bidirectional Autonomic-Gated Spotting & Recognition Module", ha="center", va="center", fontsize=7.0, fontweight="bold", style="italic")

    # --- TOP HALF: Dual Extraction + MNCFilter 3D U-Net-like Prism ---
    _tilted_img_card(fig, ax, 0.072, 0.885, 0.068, 0.150, vis["apex"], ec="#111111")
    ax.text(0.072, 0.785, r"$I_t$", ha="center", va="center", fontsize=7.0, fontweight="bold", style="italic")
    _tilted_img_card(fig, ax, 0.072, 0.675, 0.068, 0.150, vis["mid"], ec="#111111")
    ax.text(0.072, 0.575, r"$I_{t-k}$", ha="center", va="center", fontsize=7.0, fontweight="bold", style="italic")

    _rbox(ax, 0.160, 0.735, 0.135, 0.125, "Cauchy Strain &\n7-ROI POS/BCG", fc="#DCEBF7", ec="#5499C7", fs=6.3, bold=True, rad=0.05)
    _arr(ax, (0.110, 0.880), (0.158, 0.815), lw=1.05)
    _arr(ax, (0.110, 0.690), (0.158, 0.770), lw=1.05)

    # Extracted map cards X_kin, X_phys
    _tilted_img_card(fig, ax, 0.355, 0.800, 0.068, 0.145, vis["flow_rgb"], ec="#2E86C1")
    ax.text(0.355, 0.700, r"$X_{\mathrm{kin}}$", ha="center", va="center", fontsize=7.0, fontweight="bold", style="italic")
    _rbox(ax, 0.332, 0.575, 0.048, 0.078, r"$X_{\mathrm{phys}}$", fc="#C0C0C0", ec="#333333", fs=6.6, bold=True, rad=0.004)
    _arr(ax, (0.297, 0.790), (0.318, 0.800), lw=1.05)
    _arr(ax, (0.297, 0.760), (0.330, 0.615), lw=1.05)

    _op_circle(ax, 0.422, 0.745, "C", r=0.015, ec="#222222", fs=6.8)
    _arr(ax, (0.391, 0.800), (0.408, 0.755), lw=1.0)
    _arr(ax, (0.382, 0.615), (0.408, 0.735), lw=1.0)

    # Block 3D U-shaped MNCFilter Network (exact style of Image 3 blue Magnification Network!)
    _rbox(ax, 0.468, 0.595, 0.255, 0.255, "", fc="#F4F9FC", ec="#2E86C1", ls="--", lw=0.9, rad=0.01, z=1)
    ax.text(0.595, 0.618, "MNCFilter Noise-Cancel Net", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#2471A3", style="italic")
    bar_specs = [
        (0.485, 0.665, 0.022, 0.165, "#85C1E9"),
        (0.515, 0.680, 0.022, 0.135, "#5DADE2"),
        (0.545, 0.695, 0.024, 0.105, "#2E86C1"),
        (0.578, 0.710, 0.032, 0.075, "#1F618D"),
        (0.620, 0.695, 0.024, 0.105, "#2E86C1"),
        (0.652, 0.680, 0.022, 0.135, "#5DADE2"),
        (0.682, 0.665, 0.022, 0.165, "#85C1E9"),
    ]
    for bx, by, bw, bh, bc in bar_specs:
        _rbox(ax, bx, by, bw, bh, "", fc=bc, ec="#1B4F72", lw=0.7, rad=0.003, z=3)
    _arr(ax, (0.439, 0.745), (0.466, 0.745), lw=2.0, col="#7F8C8D", ms=10.0)

    # Output cleaned card on top right + InfoNCE pill
    _tilted_img_card(fig, ax, 0.835, 0.765, 0.068, 0.145, vis["strain_gated"], ec="#117864")
    ax.text(0.835, 0.665, r"$\tilde{X}_{\mathrm{phys}}$", ha="center", va="center", fontsize=7.0, fontweight="bold", style="italic")
    _arr(ax, (0.725, 0.745), (0.796, 0.760), lw=2.0, col="#7F8C8D", ms=10.0)

    _rbox(ax, 0.560, 0.895, 0.062, 0.062, r"$\mathcal{L}_{\mathrm{NCE}}$", fc="#FADBD8", ec="#E6B0AA", fs=6.8, bold=True, rad=0.022)
    ax.plot([0.355, 0.355, 0.558], [0.875, 0.926, 0.926], color="#222222", lw=0.9)
    ax.plot([0.835, 0.835, 0.624], [0.842, 0.926, 0.926], color="#222222", lw=0.9)

    # --- BOTTOM HALF: Dual-Stream Bi-Mamba Stages + Heads + Legend ---
    # Kinematic & Gated Temporal Stream container (dashed orange)
    _rbox(ax, 0.085, 0.255, 0.635, 0.205, "", fc="#FFFDF9", ec="#E67E22", ls="--", lw=0.95, rad=0.01, z=1)
    ax.text(0.165, 0.275, "Kinematic Bi-Mamba Stream", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#D35400", style="italic")

    stages = [(0.110, "Stem"), (0.265, "Layer"), (0.425, "Layer"), (0.580, "Layer")]
    for si, (sx, slbl) in enumerate(stages):
        _rbox(ax, sx, 0.295, 0.115, 0.150, "", fc="#FFFFFF", ec="#2C3E50", ls="--", lw=0.75, rad=0.01, z=2)
        ax.text(sx + 0.0575, 0.430, f"Stage {si+1}", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)
        _rbox(ax, sx + 0.008, 0.305, 0.030, 0.105, slbl, fc="#D5D8DC", ec="#566573", fs=5.3, bold=True, rot=90, rad=0.004, z=3)
        _rbox(ax, sx + 0.044, 0.305, 0.062, 0.105, "Bi-SSM\nBlock", fc="#F39C12", ec="#B9770E", tc="#FFFFFF", fs=5.7, bold=True, rad=0.012, z=3)
        if si < 3:
            if si == 1:
                _op_circle(ax, 0.402, 0.358, r"$\otimes$", r=0.019, fs=7.5)
                _arr(ax, (sx + 0.116, 0.358), (0.391, 0.358), lw=0.95)
                _arr(ax, (0.413, 0.358), (stages[si + 1][0] - 0.002, 0.358), lw=0.95)
            else:
                _arr(ax, (sx + 0.116, 0.358), (stages[si + 1][0] - 0.002, 0.358), lw=0.95)

    # Top flow route from X_kin & cleaned Phys into Stage 1
    ax.plot([0.875, 0.905, 0.905, 0.095, 0.095], [0.765, 0.765, 0.560, 0.560, 0.365], color="#222222", lw=0.95)
    _arr(ax, (0.095, 0.365), (0.116, 0.365), lw=0.95)

    # Classifier / Multi-task head + Loss pill on right
    _rbox(ax, 0.760, 0.280, 0.048, 0.165, "Multi-Task\nHeads", fc="#2ECC71", ec="#1E8449", tc="#FFFFFF", fs=5.8, bold=True, rot=90, rad=0.006)
    _arr(ax, (0.720, 0.358), (0.758, 0.358), lw=1.1)
    _rbox(ax, 0.845, 0.325, 0.095, 0.070, r"$\mathcal{L}_{\mathrm{spot}} + \mathcal{L}_{\mathrm{cls}}$", fc="#FADBD8", ec="#E6B0AA", fs=6.6, bold=True, rad=0.022)
    _arr(ax, (0.810, 0.358), (0.843, 0.358), lw=1.1)

    # Bottom Green Vascular / Autonomic Gate Stream
    _rbox(ax, 0.085, 0.035, 0.350, 0.195, "", fc="#F4FBF6", ec="#27AE60", ls="--", lw=0.95, rad=0.01, z=1)
    ax.text(0.185, 0.055, "Autonomic Vascular Stream", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#1E8449", style="italic")
    _trapezoid(ax, 0.140, 0.095, 0.088, 0.110, narrow_right=False, shrink=0.22, label="PhysStem", fc="#229954", ec="#145A32", fs=5.8)
    _tilted_img_card(fig, ax, 0.325, 0.150, 0.068, 0.115, vis["strain_norm"], ec="#1E8449")
    _arr(ax, (0.230, 0.150), (0.285, 0.150), lw=1.0)
    # Gate injection wire going up into circle multiply node between Stage 2 & Stage 3
    ax.plot([0.365, 0.402, 0.402], [0.150, 0.150, 0.342], color="#B7950B", lw=1.1)
    _arr(ax, (0.402, 0.300), (0.402, 0.342), col="#B7950B", lw=1.1)

    # Bottom Right Sleek Legend Box (Exact AMMSM Fig 2 look)
    _rbox(ax, 0.495, 0.045, 0.445, 0.165, "", fc="#FFFFFF", ec="#222222", ls="--", lw=0.95, rad=0.018, z=2)
    _op_circle(ax, 0.545, 0.155, "C", r=0.021, fs=6.8)
    ax.text(0.630, 0.155, "Channel Concat", ha="center", va="center", fontsize=6.3, fontweight="bold")
    _op_circle(ax, 0.755, 0.155, r"$\otimes$", r=0.021, fs=7.6)
    ax.text(0.855, 0.155, "Autonomic Gate", ha="center", va="center", fontsize=6.3, fontweight="bold")
    _op_circle(ax, 0.545, 0.090, r"$-$", r=0.021, fs=7.8)
    ax.text(0.630, 0.090, "MNC Subtraction", ha="center", va="center", fontsize=6.3, fontweight="bold")
    _op_circle(ax, 0.755, 0.090, r"$\oplus$", r=0.021, fs=7.6)
    ax.text(0.855, 0.090, "Residual Add", ha="center", va="center", fontsize=6.3, fontweight="bold")

    fig.savefig(out_dir / "fig_v2_3_dual_stream_overview.pdf")
    fig.savefig(out_dir / "fig_v2_3_dual_stream_overview.png", dpi=240)
    plt.close(fig)


# ==============================================================================
# FIGURE 4: Circuit Architecture of One VascuMambaLayer (Style of Attached Image 4 / AMMSM Fig 3)
# ==============================================================================
def make_v2_4_bi_ssm_circuit(vis: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(7.16, 2.75), dpi=300)
    ax = fig.add_axes([0.008, 0.02, 0.984, 0.95])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Left Box: Autonomic Suppression of Non-ME Regions (like Sparse Activation in Image 4)
    _rbox(ax, 0.015, 0.08, 0.165, 0.84, "", fc="#FFFFFF", ec="#222222", lw=0.85, rad=0.022, z=1)
    ax.text(0.098, 0.875, "Autonomic Gating", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#D35400")
    _tilted_img_card(fig, ax, 0.068, 0.695, 0.078, 0.25, vis["strain_norm"], ec="#2C3E50")
    ax.text(0.140, 0.72, "Raw\nStrain", ha="center", va="center", fontsize=5.8, fontweight="bold")
    _arr(ax, (0.068, 0.56), (0.068, 0.45), lw=1.1)
    ax.text(0.098, 0.505, r"$\odot\ g_t^{\mathrm{eff}}$", ha="left", va="center", fontsize=6.4, fontweight="bold", color="#9A7D0A")
    _tilted_img_card(fig, ax, 0.068, 0.285, 0.078, 0.25, vis["strain_gated"], ec="#1E8449")
    ax.text(0.140, 0.285, "Gated\n12-AU", ha="center", va="center", fontsize=5.8, fontweight="bold")

    # Post-stem DWConv + Residual Add + tall LN
    _arr(ax, (0.181, 0.48), (0.205, 0.48), lw=1.0)
    _rbox(ax, 0.207, 0.34, 0.030, 0.28, "DWConv", fc="#7FB3D5", ec="#1B4F72", tc="#111111", fs=5.8, bold=True, rot=90, rad=0.006)
    _arr(ax, (0.238, 0.48), (0.256, 0.48), lw=1.0)
    _op_circle(ax, 0.268, 0.48, r"$\oplus$", r=0.014, fs=7.5)
    # Bypass wire under DWConv
    ax.plot([0.193, 0.193, 0.268, 0.268], [0.48, 0.67, 0.67, 0.496], color="#222222", lw=0.85)
    _arr(ax, (0.268, 0.54), (0.268, 0.496), lw=0.85)
    _arr(ax, (0.283, 0.48), (0.303, 0.48), lw=1.0)

    # Tall Green LN
    _rbox(ax, 0.305, 0.14, 0.032, 0.68, "LN", fc="#239B56", ec="#145A32", tc="#FFFFFF", fs=6.4, bold=True, rot=90, rad=0.008)

    # Main Autonomic Bi-SSM Block Outer Box
    _rbox(ax, 0.360, 0.12, 0.415, 0.76, "", fc="#FFFFFF", ec="#222222", lw=0.9, rad=0.025, z=1)
    ax.text(0.695, 0.825, "Bi-SSM Block", ha="center", va="center", fontsize=7.0, fontweight="bold")

    # Splits inside Bi-SSM Block
    _arr(ax, (0.338, 0.48), (0.378, 0.48), lw=1.0)
    ax.plot([0.368, 0.368, 0.388], [0.48, 0.64, 0.64], color="#222222", lw=0.9)
    _arr(ax, (0.368, 0.64), (0.388, 0.64), lw=0.9)
    ax.plot([0.368, 0.368, 0.388], [0.48, 0.29, 0.29], color="#222222", lw=0.9)
    _arr(ax, (0.368, 0.29), (0.388, 0.29), lw=0.9)

    # Top Linear, DWConv, SiLU circle, and Yellow Triton SSM core
    _rbox(ax, 0.390, 0.51, 0.032, 0.26, "Linear", fc="#D5D8DC", ec="#566573", fs=5.8, bold=True, rot=90, rad=0.006)
    _rbox(ax, 0.390, 0.19, 0.032, 0.22, "Linear", fc="#D5D8DC", ec="#566573", fs=5.8, bold=True, rot=90, rad=0.006)

    # Arrow for A = -mu I - exp(A_log)
    ax.plot([0.423, 0.553], [0.71, 0.71], color="#222222", lw=0.95)
    _arr(ax, (0.480, 0.71), (0.553, 0.71), lw=0.95)
    ax.text(0.490, 0.742, r"$A \prec 0$", ha="center", va="center", fontsize=6.5, fontweight="bold")

    # DWConv -> SiLU -> Delta, B, C into Yellow Triton SSM
    _arr(ax, (0.423, 0.59), (0.433, 0.59), lw=0.95)
    _rbox(ax, 0.435, 0.47, 0.027, 0.21, "DWConv", fc="#AED6F1", ec="#2471A3", fs=5.2, bold=True, rot=90, rad=0.006)
    _arr(ax, (0.463, 0.575), (0.471, 0.575), lw=0.95)
    _op_circle(ax, 0.480, 0.575, r"$\sigma$", r=0.019, fs=6.8)

    # Three crisp lines X, B, Delta/C entering Yellow Triton SSM
    for yy, lbl in [(0.625, r"$X_k$"), (0.545, r"$\Delta_t, B_t$"), (0.465, r"$C_t$")]:
        ax.plot([0.490, 0.502, 0.553], [0.575 if yy != 0.545 else 0.545, yy, yy], color="#222222", lw=0.85)
        _arr(ax, (0.525, yy), (0.553, yy), lw=0.85, ms=6.5)
        ax.text(0.526, yy + 0.028, lbl, ha="center", va="center", fontsize=5.3, fontweight="bold")

    # Autonomic Gate g_eff feeding up from below into Delta_t, B_t
    ax.text(0.476, 0.195, r"$g_t^{\mathrm{eff}}$ (from $X_{\mathrm{phys}}$)", ha="center", va="center", fontsize=5.4, fontweight="bold", color="#9A7D0A")
    _op_circle(ax, 0.476, 0.38, r"$\otimes$", r=0.019, fc="#FEF9E7", ec="#B7950B", fs=6.8)
    _arr(ax, (0.476, 0.23), (0.476, 0.359), col="#B7950B", lw=1.0)
    ax.plot([0.487, 0.502, 0.502], [0.38, 0.38, 0.545], color="#B7950B", lw=1.0, zorder=6)

    # Tall Bright-Yellow Triton SSM Block (Fwd + Bwd)
    _rbox(ax, 0.555, 0.39, 0.042, 0.36, "Triton SSM\n(Fwd+Bwd)", fc="#F7DC6F", ec="#B7950B", tc="#111111", fs=5.6, bold=True, rot=90, rad=0.008)

    # Y output -> Green LN -> Multiply with Z -> Linear Out
    _arr(ax, (0.598, 0.57), (0.621, 0.57), lw=0.95)
    ax.text(0.609, 0.602, r"$Y$", ha="center", va="center", fontsize=6.4, fontweight="bold")
    _rbox(ax, 0.623, 0.43, 0.028, 0.28, "LN", fc="#239B56", ec="#145A32", tc="#FFFFFF", fs=5.8, bold=True, rot=90, rad=0.006)
    _arr(ax, (0.652, 0.57), (0.668, 0.57), lw=0.95)
    _op_circle(ax, 0.680, 0.57, r"$\otimes$", r=0.021, fs=7.5)

    # Bottom Z skip line
    ax.plot([0.423, 0.680, 0.680], [0.29, 0.29, 0.547], color="#222222", lw=0.95)
    _arr(ax, (0.680, 0.42), (0.680, 0.547), lw=0.95)
    ax.text(0.560, 0.315, r"$Z$", ha="center", va="center", fontsize=6.4, fontweight="bold")

    _arr(ax, (0.692, 0.57), (0.713, 0.57), lw=0.95)
    _rbox(ax, 0.715, 0.42, 0.032, 0.30, "Linear", fc="#D5D8DC", ec="#566573", fs=5.8, bold=True, rot=90, rad=0.006)

    # Post Bi-SSM Residual + DWConv + Residual + LN + FFN + Residual (exact Image 4 right tail)
    _arr(ax, (0.748, 0.48), (0.782, 0.48), lw=0.95)
    _op_circle(ax, 0.795, 0.48, r"$\oplus$", r=0.021, fs=7.5)
    # Outer bypass from before LN
    ax.plot([0.291, 0.291, 0.795, 0.795], [0.48, 0.93, 0.93, 0.503], color="#222222", lw=0.85)
    _arr(ax, (0.795, 0.60), (0.795, 0.503), lw=0.85)

    _arr(ax, (0.808, 0.48), (0.820, 0.48), lw=0.95)
    _rbox(ax, 0.822, 0.34, 0.028, 0.28, "DWConv", fc="#7FB3D5", ec="#1B4F72", fs=5.5, bold=True, rot=90, rad=0.006)
    _arr(ax, (0.851, 0.48), (0.861, 0.48), lw=0.95)
    _op_circle(ax, 0.873, 0.48, r"$\oplus$", r=0.020, fs=7.0)
    ax.plot([0.812, 0.812, 0.873, 0.873], [0.48, 0.67, 0.67, 0.502], color="#222222", lw=0.85)
    _arr(ax, (0.873, 0.56), (0.873, 0.502), lw=0.85)

    _arr(ax, (0.885, 0.48), (0.897, 0.48), lw=0.95)
    _rbox(ax, 0.899, 0.14, 0.024, 0.68, "LN", fc="#239B56", ec="#145A32", tc="#FFFFFF", fs=5.8, bold=True, rot=90, rad=0.006)
    _arr(ax, (0.924, 0.48), (0.933, 0.48), lw=0.95)
    _rbox(ax, 0.935, 0.14, 0.026, 0.68, "FFN", fc="#B7950B", ec="#7D6608", tc="#FFFFFF", fs=5.8, bold=True, rot=90, rad=0.006)
    _arr(ax, (0.962, 0.48), (0.970, 0.48), lw=0.95)
    _op_circle(ax, 0.982, 0.48, r"$\oplus$", r=0.019, fs=6.8)
    ax.plot([0.890, 0.890, 0.982, 0.982], [0.48, 0.88, 0.88, 0.501], color="#222222", lw=0.85)
    _arr(ax, (0.982, 0.58), (0.982, 0.501), lw=0.85)

    fig.savefig(out_dir / "fig_v2_4_bi_ssm_circuit.pdf")
    fig.savefig(out_dir / "fig_v2_4_bi_ssm_circuit.png", dpi=240)
    plt.close(fig)


def main() -> None:
    _setup_rc()
    out_dir = ROOT / "paper" / "tbiom" / "figures" / "candidates_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = _load_s01_visuals()
    make_v2_fig1_framework(vis, out_dir)
    make_v2_2_tensor_gating(out_dir)
    make_v2_3_dual_stream_overview(vis, out_dir)
    make_v2_4_bi_ssm_circuit(vis, out_dir)
    print(f"Generated 4 v2 IEEE-style diagrams in {out_dir}")


if __name__ == "__main__":
    main()
