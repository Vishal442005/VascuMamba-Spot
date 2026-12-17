"""Generate a 100% genuine held-out SMIC-E qualitative diagnostic figure (replacing synthetic fig3)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from vascumamba_spot.data.cache_dataset import CachedFeatureDataset, collate_variable_sequences
from vascumamba_spot.data.manifests import generate_loso_folds, load_manifest
from vascumamba_spot.engine import set_deterministic_seed, train_one_epoch
from vascumamba_spot.losses import VascuMambaCompositeLoss
from vascumamba_spot.models import VascuMambaConfig, VascuMambaSpot
from vascumamba_spot.visualization.plots import set_pub_style


def train_and_infer_subject(
    manifest: Path,
    cache: Path,
    target_subject: str,
    target_video_substrings: list[str],
    epochs: int,
    device: torch.device,
) -> list[dict]:
    records = load_manifest(manifest)
    folds = generate_loso_folds(records)
    fold = next(f for f in folds if f.test_subject == target_subject)

    set_deterministic_seed(42)
    tr_ds = CachedFeatureDataset(
        fold.train_records, cache, emotion_scheme="3cls", max_seq_len=450 if "e_long" in str(cache) else None, training=True
    )
    te_recs = []
    for sub_str in target_video_substrings:
        matches = [r for r in fold.test_records if sub_str in r.video_id]
        assert matches, f"No video matching {sub_str} for {target_subject}"
        te_recs.append(matches[0])
    te_ds = CachedFeatureDataset(te_recs, cache, emotion_scheme="3cls", training=False)
    tr_loader = DataLoader(tr_ds, batch_size=2, shuffle=True, collate_fn=collate_variable_sequences)

    def _run_model(kin_only: bool) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]:
        print(f"[qual] training {manifest.stem} fold={target_subject} kin_only={kin_only} ...", flush=True)
        m = VascuMambaSpot(
            VascuMambaConfig(
                num_classes=3, d_model=128, num_layers=3, kinematic_only=kin_only, use_autonomic_gate=not kin_only
            )
        ).to(device)
        crit = VascuMambaCompositeLoss().to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
        for _ in range(epochs):
            train_one_epoch(m, tr_loader, opt, crit, device)
        m.eval()
        out_list = []
        for idx, rec in enumerate(te_recs):
            sample = te_ds[idx]
            with torch.no_grad():
                xk = sample["x_kin"].unsqueeze(0).to(device)
                xp = sample["x_phys"].unsqueeze(0).to(device)
                hr = sample["has_rgb"].unsqueeze(0).to(device)
                dt = torch.tensor([1.0 / max(rec.fps, 1.0)], device=device)
                xp_clean = m.mnc_filter(xp, xk) if (not kin_only and m.mnc_filter is not None) else None
                out = m(xk, xp, has_rgb=hr, dt_frame=dt)
                prob = out["apex_prob"][0].cpu().numpy()
                gate = out["gate_mean"][0].cpu().numpy() if not kin_only else None
                rppg = xp_clean[0, :, :7].mean(dim=-1).cpu().numpy() if xp_clean is not None else None
                out_list.append((prob, gate, rppg))
        del m, crit, opt
        return out_list

    res_vascu = _run_model(kin_only=False)
    res_kin = _run_model(kin_only=True)
    results = []
    for idx, rec in enumerate(te_recs):
        sample0 = te_ds[idx]
        p_vascu, gate_arr, rppg_arr = res_vascu[idx]
        p_kin, _, _ = res_kin[idx]
        results.append(
            {
                "record": rec,
                "strain": sample0["x_kin"].abs().mean(dim=-1).numpy(),
                "rppg_clean": rppg_arr,
                "gate": gate_arr,
                "p_kin": p_kin,
                "p_vascu": p_vascu,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate genuine SMIC-E held-out qualitative figure.")
    parser.add_argument("--out-fig", type=Path, default=Path("paper/tbiom/figures/fig_real_qualitative.pdf"))
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (a) & (b): Train held-out s01 on SMIC-E-long ONCE and infer s01_01 (ME) & s01_04 (non-ME motion)
    case_s01, case_s01_b = train_and_infer_subject(
        Path("data/smic_e_long.jsonl"), Path("cache/smic_e_long.h5"), "s01", ["s01_01", "s01_04"], args.epochs, device
    )
    # (c) Real held-out s12 on SMIC-E-NIR (25 fps monochrome fallback)
    nir_recs = load_manifest(Path("data/smic_nir.jsonl"))
    sub_nir = "s12"
    vid_nir = next(r.video_id for r in nir_recs if r.subject_id == sub_nir)
    case_nir = train_and_infer_subject(
        Path("data/smic_nir.jsonl"), Path("cache/smic_nir.h5"), sub_nir, [vid_nir.split("_")[-1]], args.epochs, device
    )[0]

    set_pub_style()
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 5.2), constrained_layout=True)

    panels = [
        ("(a) Held-out s01_01 (100 fps RGB)\nTrue ME Interval Detection", case_s01, "#009E73", True),
        ("(b) Held-out s01_04 (100 fps RGB)\nNon-ME Motion Suppression", case_s01_b, "#0072B2", False),
        (f"(c) Held-out NIR ({sub_nir}, 25 fps Mono)\nMonochrome Fallback ($g_{{min}}^{{mono}}=0.50$)", case_nir, "#D55E00", False),
    ]

    for col, (title, d, span_col, zoom_me) in enumerate(panels):
        rec = d["record"]
        t = np.arange(len(d["strain"]), dtype=np.float32) / rec.fps
        for ann in rec.annotations:
            w0, w1 = ann.onset / rec.fps, ann.offset / rec.fps
            for row in range(3):
                axes[row, col].axvspan(w0, w1, color=span_col, alpha=0.16, label="GT ME" if row == 0 else None)

        axes[0, col].plot(t, d["strain"], color="#0072B2", lw=1.0, zorder=2, label="Mean |Strain|")
        s_min, s_max = float(d["strain"].min()), float(d["strain"].max())
        s_span = max(s_max - s_min, 1e-6)
        axes[0, col].set_ylim(s_min - 0.05 * s_span, s_max + 0.42 * s_span)

        ax2 = axes[0, col].twinx()
        ax2.plot(t, d["rppg_clean"], color="#CC79A7", lw=0.85, alpha=0.82, zorder=1, label="MNC-rPPG")
        r_min, r_max = float(d["rppg_clean"].min()), float(d["rppg_clean"].max())
        r_span = max(r_max - r_min, 1e-6)
        ax2.set_ylim(r_min - 0.05 * r_span, r_max + 0.45 * r_span)
        ax2.tick_params(axis="y", labelsize=6, colors="#CC79A7")
        axes[0, col].set_title(title, fontsize=8.2)
        if col == 0:
            axes[0, col].set_ylabel("Strain / rPPG")
            h1, l1 = axes[0, col].get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            leg0 = ax2.legend(
                h1 + h2,
                l1 + l2,
                loc="upper left",
                ncol=2,
                fontsize=6.2,
                frameon=True,
                facecolor="white",
                framealpha=0.96,
                edgecolor="#CCCCCC",
                handlelength=1.2,
                columnspacing=0.8,
            )
            leg0.set_zorder(30)

        axes[1, col].plot(t, d["gate"], color="#009E73", lw=1.2, zorder=3)
        axes[1, col].set_ylim(-0.02, 1.02)
        if col == 0:
            axes[1, col].set_ylabel(r"Gate $g_t^{\mathrm{eff}}$")

        axes[2, col].plot(t, d["p_kin"], color="#D55E00", ls="--", lw=1.1, zorder=2, label="Kinematic-Only")
        axes[2, col].plot(t, d["p_vascu"], color="#000000", lw=1.3, zorder=3, label="VascuMamba-Spot")
        axes[2, col].set_ylim(-0.02, max(0.35, float(max(d["p_kin"].max(), d["p_vascu"].max())) * 1.28))
        axes[2, col].set_xlabel("Time (s)")
        if col == 0:
            axes[2, col].set_ylabel(r"Apex $\hat{p}_t$")
            leg2 = axes[2, col].legend(
                loc="upper left",
                fontsize=6.3,
                frameon=True,
                facecolor="white",
                framealpha=0.96,
                edgecolor="#CCCCCC",
            )
            leg2.set_zorder(30)

        # Consented Subject 01 apex thumbnail placed on top twin axes layer so no curve overlaps it
        if zoom_me and rec.annotations:
            vdir = Path(rec.video_path)
            imgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() in {".jpg", ".png", ".bmp"})
            ap_idx = min(len(imgs) - 1, rec.annotations[0].apex)
            if imgs:
                im = cv2.cvtColor(cv2.imread(str(imgs[ap_idx])), cv2.COLOR_BGR2RGB)
                ins = ax2.inset_axes([0.76, 0.45, 0.22, 0.51], zorder=40)
                ins.imshow(im)
                ins.set_xticks([])
                ins.set_yticks([])
                ins.set_facecolor("white")
                for sp in ins.spines.values():
                    sp.set_edgecolor("#222222")
                    sp.set_linewidth(0.8)
                t_ins = ins.set_title("s01 apex", fontsize=6.2, fontweight="bold", pad=2, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
                t_ins.set_zorder(45)

    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig)
    plt.close(fig)
    print(f"Saved real held-out qualitative figure -> {args.out_fig}")


if __name__ == "__main__":
    main()
