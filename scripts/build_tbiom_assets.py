"""Programmatically build all genuine IEEE T-BIOM LaTeX tables and figures from outputs/*.json (zero hardcoding)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

PRETTY_VIS_NAMES: dict[str, str] = {
    "optical_strain_peak": "OpticalStrainPeak (He-style)",
    "mdmo_linear": r"MDMO~\cite{liumdmo2016}",
    "biwoof_linear": r"Bi-WOOF~\cite{liongbiwoof2018}",
    "ststnet_lite": r"STSTNet~\cite{liong2019ststnet}",
    "off_apexnet_lite": r"OFF-ApexNet~\cite{gan2019offapexnet}",
    "featref_lite": r"FeatRef~\cite{zhoufeatref2022}",
    "slvit_lite": r"SLViT / VideoMAE-fam.",
    "lssnet_tcn": r"LSSNet / MTSN~\cite{yulssnet2021,liongmtsn2022}",
    "htnet_lite": r"HTNet~\cite{wanghtnet2024}",
    "spotformer_lite": r"SpotFormer~\cite{dengspotformer2024}",
    "diffme_spot_lite": r"DiffME~\cite{phamdiffme2026}",
    "bigru_spot": "BiGRU-Spot",
    "transformer_spot": r"Transformer / ME-TST~\cite{guo2025metst}",
    "vascular_only_mamba": "Vascular-Only Mamba",
    "kinematic_only_mamba": r"Kin.-Only Mamba (MicroMamba/AMMSM-fam.)",
    "vascumamba_base": r"\textbf{VascuMamba-Spot (Ours)}",
}

PRETTY_MULTI_NAMES: dict[str, str] = {
    "vascumamba_base": r"\textbf{VascuMamba-Spot (Ours)}",
    "kinematic_only_mamba": "Kin.-Only Mamba",
    "vascular_only_mamba": "Vasc.-Only Mamba",
    "htnet_lite": r"HTNet~\cite{wanghtnet2024}",
    "spotformer_lite": r"SpotFormer~\cite{dengspotformer2024}",
    "lssnet_tcn": r"LSSNet~\cite{yulssnet2021}",
    "micromamba_kin": r"MicroMamba~\cite{micromamba2024}",
    "ammsm_kin": r"AMMSM~\cite{ammsm2025}",
    "diffme_spot_lite": r"DiffME~\cite{phamdiffme2026}",
    "transformer_spot": "Transformer-Spot",
    "bigru_spot": "BiGRU-Spot",
}


def _load_loso(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    alt = Path(str(path).replace("_vascumamba_base_loso.json", "_vascumamba_loso.json"))
    if alt.exists():
        return json.loads(alt.read_text(encoding="utf-8"))
    return None


def _fold_stat(data: dict[str, Any], key: str) -> tuple[float, float]:
    first_seed = next(iter(data["per_fold"]))
    vals = [float(f[key]) for f in data["per_fold"][first_seed]]
    return float(np.mean(vals)), float(np.std(vals))


def _paired_p(ref_vals: list[float], cand_vals: list[float]) -> float:
    diff = np.array(ref_vals) - np.array(cand_vals)
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        _, p = wilcoxon(ref_vals, cand_vals, zero_method="wilcox")
        return float(p)
    except Exception:
        return 1.0


def _holm_adjust(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = [1.0] * m
    prev_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        prev_max = max(prev_max, val)
        adj[idx] = prev_max
    return adj


def build_vis_table(outputs_dir: Path, out_tex: Path) -> list[dict[str, Any]]:
    order = list(PRETTY_VIS_NAMES.keys())
    rows: list[dict[str, Any]] = []
    for name in order:
        d = _load_loso(outputs_dir / f"smic_vis_{name}_loso.json")
        if d is None:
            continue
        uf1_m, uf1_s = _fold_stat(d, "uf1")
        uar_m, _ = _fold_stat(d, "uar")
        acc_m, _ = _fold_stat(d, "accuracy")
        ece_m, _ = _fold_stat(d, "ece")
        f1_m, _ = _fold_stat(d, "f1_me")
        rows.append(
            {
                "name": name,
                "label": PRETTY_VIS_NAMES[name],
                "uf1": uf1_m,
                "uf1_std": uf1_s,
                "uar": uar_m,
                "acc": acc_m,
                "ece": ece_m,
                "f1_me": f1_m,
            }
        )

    b_uf1 = max((r["uf1"] for r in rows), default=0.0)
    b_uar = max((r["uar"] for r in rows), default=0.0)
    b_acc = max((r["acc"] for r in rows), default=0.0)
    rec_eces = [r["ece"] for r in rows if r["uf1"] > 0.0]
    b_ece = min(rec_eces) if rec_eces else 0.0
    b_f1 = max((r["f1_me"] for r in rows), default=0.0)

    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method / Family & $\mathrm{UF1}\uparrow$ & $\mathrm{UAR}\uparrow$ & $\mathrm{Acc}\uparrow$ & $\mathrm{ECE}\downarrow$ & $\mathrm{F1}_{\mathrm{ME}}\uparrow$ \\",
        r"\midrule",
    ]
    for r in rows:
        if r["name"] == "vascumamba_base":
            lines.append(r"\midrule")
        uf1_s = rf"\textbf{{{r['uf1']:.3f}}}$\pm${r['uf1_std']:.2f}" if abs(r["uf1"] - b_uf1) < 1e-4 else rf"{r['uf1']:.3f}$\pm${r['uf1_std']:.2f}"
        uar_s = rf"\textbf{{{r['uar']:.3f}}}" if abs(r["uar"] - b_uar) < 1e-4 else f"{r['uar']:.3f}"
        acc_s = rf"\textbf{{{r['acc']:.3f}}}" if abs(r["acc"] - b_acc) < 1e-4 else f"{r['acc']:.3f}"
        ece_s = "--" if r["uf1"] == 0.0 else (rf"\textbf{{{r['ece']:.3f}}}" if abs(r["ece"] - b_ece) < 1e-4 else f"{r['ece']:.3f}")
        f1_s = rf"\textbf{{{r['f1_me']:.3f}}}" if (b_f1 > 0.0 and abs(r["f1_me"] - b_f1) < 1e-4) else f"{r['f1_me']:.3f}"
        lines.append(f"{r['label']} & {uf1_s} & {uar_s} & {acc_s} & {ece_s} & {f1_s} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")
    return rows


def build_multiset_nir_table(outputs_dir: Path, out_tex: Path) -> list[dict[str, Any]]:
    specs = [
        ("SMIC-E-long (100 fps)", "smic_e_long", ["htnet_lite", "spotformer_lite", "lssnet_tcn", "vascumamba_base"]),
        ("SMIC-E-HS (100 fps)", "smic_hs", ["spotformer_lite", "htnet_lite", "lssnet_tcn", "micromamba_kin", "ammsm_kin", "diffme_spot_lite", "vascumamba_base"]),
        (
            "SMIC-E-NIR (25 fps Mono)",
            "smic_nir",
            ["lssnet_tcn", "htnet_lite", "spotformer_lite", "diffme_spot_lite", "bigru_spot", "transformer_spot", "kinematic_only_mamba", "vascular_only_mamba", "vascumamba_base"],
        ),
    ]
    lines = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Dataset & Method & $\mathrm{F1}_{\mathrm{ME}}\uparrow$ & $\mathrm{STR\text{-}F1}\uparrow$ & $\mathrm{FP}_{\mathrm{ME}}\downarrow$ & $\mathrm{UF1}\uparrow$ & $\mathrm{UAR}\uparrow$ & $\mathrm{ECE}\downarrow$ \\",
        r"\midrule",
    ]
    nir_rows_out: list[dict[str, Any]] = []
    first = True
    for ds_lbl, prefix, models in specs:
        ds_rows = []
        for m in models:
            d = _load_loso(outputs_dir / f"{prefix}_{m}_loso.json")
            if d is None:
                continue
            row = {
                "name": m,
                "label": PRETTY_MULTI_NAMES.get(m, m),
                "f1_me": _fold_stat(d, "f1_me")[0],
                "str_f1": _fold_stat(d, "str_f1_me")[0],
                "fp_me": _fold_stat(d, "fp_me")[0],
                "uf1": _fold_stat(d, "uf1")[0],
                "uar": _fold_stat(d, "uar")[0],
                "ece": _fold_stat(d, "ece")[0],
            }
            ds_rows.append(row)
            if prefix == "smic_nir":
                nir_rows_out.append(row)
        if not ds_rows:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        b_f1 = max(r["f1_me"] for r in ds_rows)
        b_str = max(r["str_f1"] for r in ds_rows)
        b_fp = min(r["fp_me"] for r in ds_rows)
        b_uf1 = max(r["uf1"] for r in ds_rows)
        b_uar = max(r["uar"] for r in ds_rows)
        b_ece = min(r["ece"] for r in ds_rows)
        for r in ds_rows:
            f1_s = rf"\textbf{{{r['f1_me']:.3f}}}" if abs(r["f1_me"] - b_f1) < 1e-4 else f"{r['f1_me']:.3f}"
            str_s = rf"\textbf{{{r['str_f1']:.3f}}}" if abs(r["str_f1"] - b_str) < 1e-4 else f"{r['str_f1']:.3f}"
            fp_s = rf"\textbf{{{r['fp_me']:.2f}}}" if abs(r["fp_me"] - b_fp) < 1e-3 else f"{r['fp_me']:.2f}"
            uf1_s = rf"\textbf{{{r['uf1']:.3f}}}" if abs(r["uf1"] - b_uf1) < 1e-4 else f"{r['uf1']:.3f}"
            uar_s = rf"\textbf{{{r['uar']:.3f}}}" if abs(r["uar"] - b_uar) < 1e-4 else f"{r['uar']:.3f}"
            ece_s = rf"\textbf{{{r['ece']:.3f}}}" if abs(r["ece"] - b_ece) < 1e-4 else f"{r['ece']:.3f}"
            lines.append(f"{ds_lbl} & {r['label']} & {f1_s} & {str_s} & {fp_s} & {uf1_s} & {uar_s} & {ece_s} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")
    return nir_rows_out


def build_ablation_table(outputs_dir: Path, out_tex: Path) -> list[dict[str, Any]]:
    abl_path = outputs_dir / "smic_vis_ablations.json"
    if not abl_path.exists():
        return []
    data = json.loads(abl_path.read_text(encoding="utf-8"))
    ref = data.get("Full_VascuMamba")
    ref_uf1s = [float(f["uf1"]) for f in ref["folds"]] if ref else []

    raw_rows = []
    p_raws = []
    for k in sorted(data.keys()):
        if k in {"Full_VascuMamba", "ABL10_No_BIOPAC_Distill"}:
            continue
        folds = data[k]["folds"]
        uf1s = [float(f["uf1"]) for f in folds]
        uars = [float(f["uar"]) for f in folds]
        fps = [float(f["fp_me"]) for f in folds]
        eces = [float(f["ece"]) for f in folds]
        f1s = [float(f["f1_me"]) for f in folds]
        raw_rows.append((k, np.mean(f1s), np.mean(fps), np.mean(uf1s), np.mean(uars), np.mean(eces)))
        p_raws.append(_paired_p(ref_uf1s, uf1s) if ref_uf1s else 1.0)

    p_adjs = _holm_adjust(p_raws) if p_raws else []
    abl_labels = {
        "ABL1_Kinematic_Only": r"\texttt{ABL-1} Kinematic-Only ($g_t{=}1$)",
        "ABL2_Vascular_Only": r"\texttt{ABL-2} Vascular-Only",
        "ABL3a_Additive_Gate": r"\texttt{ABL-3a} Additive Gate",
        "ABL3b_Concat_Fusion": r"\texttt{ABL-3b} Concatenation Fusion",
        "ABL4_Unidirectional": r"\texttt{ABL-4} Unidirectional Mamba",
        "ABL5_No_InfoNCE": r"\texttt{ABL-5} No Cross-Modal InfoNCE",
        "ABL6a_Transformer_MHSA": r"\texttt{ABL-6a} Transformer MHSA",
        "ABL6b_BiGRU": r"\texttt{ABL-6b} Bi-GRU Backbone",
        "ABL7_Global_Face_ROI": r"\texttt{ABL-7} Global Face Pool",
        "ABL8_No_MNC_Filter": r"\texttt{ABL-8} No $\mathrm{MNCFilter}$",
    }

    all_entries = list(raw_rows)
    if ref:
        rm = ref["mean"]
        all_entries.append(("Full_VascuMamba", float(rm["f1_me"]), float(rm["fp_me"]), float(rm["uf1"]), float(rm["uar"]), float(rm["ece"])))

    b_f1 = max((r[1] for r in all_entries), default=0.0)
    b_fp = min((r[2] for r in all_entries), default=0.0)
    b_uf1 = max((r[3] for r in all_entries), default=0.0)
    b_uar = max((r[4] for r in all_entries), default=0.0)
    b_ece = min((r[5] for r in all_entries), default=0.0)

    def _fmt(row_t: tuple[str, float, float, float, float, float], lbl: str, p_str: str) -> str:
        _, f1, fp, uf1, uar, ece = row_t
        f1_s = rf"\textbf{{{f1:.3f}}}" if abs(f1 - b_f1) < 1e-4 else f"{f1:.3f}"
        fp_s = rf"\textbf{{{fp:.2f}}}" if abs(fp - b_fp) < 1e-3 else f"{fp:.2f}"
        uf1_s = rf"\textbf{{{uf1:.3f}}}" if abs(uf1 - b_uf1) < 1e-4 else f"{uf1:.3f}"
        uar_s = rf"\textbf{{{uar:.3f}}}" if abs(uar - b_uar) < 1e-4 else f"{uar:.3f}"
        ece_s = rf"\textbf{{{ece:.3f}}}" if abs(ece - b_ece) < 1e-4 else f"{ece:.3f}"
        return f"{lbl} & {f1_s} & {fp_s} & {uf1_s} & {uar_s} & {ece_s} & {p_str} \\\\"

    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Variant & $\mathrm{F1}_{\mathrm{ME}}\uparrow$ & $\mathrm{FP}_{\mathrm{ME}}\downarrow$ & $\mathrm{UF1}\uparrow$ & $\mathrm{UAR}\uparrow$ & $\mathrm{ECE}\downarrow$ & $p_{\mathrm{adj}}$ \\",
        r"\midrule",
    ]
    out_rows = []
    for row_t, p_adj in zip(raw_rows, p_adjs):
        k, f1, fp, uf1, uar, ece = row_t
        lines.append(_fmt(row_t, abl_labels.get(k, k.replace("_", r"\_")), f"{p_adj:.3f}"))
        out_rows.append({"key": k, "f1_me": float(f1), "fp_me": float(fp), "uf1": float(uf1), "uar": float(uar), "ece": float(ece), "p_adj": float(p_adj)})

    if ref:
        rm = ref["mean"]
        ref_t = ("Full_VascuMamba", float(rm["f1_me"]), float(rm["fp_me"]), float(rm["uf1"]), float(rm["uar"]), float(rm["ece"]))
        lines.append(r"\midrule")
        lines.append(_fmt(ref_t, r"\textbf{Full VascuMamba-Spot}", "--"))
        out_rows.append({"key": "Full", "f1_me": float(rm["f1_me"]), "fp_me": float(rm["fp_me"]), "uf1": float(rm["uf1"]), "uar": float(rm["uar"]), "ece": float(rm["ece"]), "p_adj": 1.0})

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")
    return out_rows


def build_cross_loso_table(outputs_dir: Path, out_tex: Path) -> None:
    cross_specs = [
        ("VIS (25 fps RGB) $\\to$ NIR (25 fps Mono)", "cross_loso_vis_to_nir.json"),
        ("NIR (25 fps Mono) $\\to$ VIS (25 fps RGB)", "cross_loso_nir_to_vis.json"),
        ("HS (100 fps RGB) $\\to$ VIS (25 fps RGB)", "cross_loso_hs_to_vis.json"),
    ]
    lines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Subject-Disjoint Transfer & Method & $\mathrm{F1}_{\mathrm{ME}}\uparrow$ & $\mathrm{UF1}\uparrow$ & $\mathrm{UAR}\uparrow$ & $\mathrm{ECE}\downarrow$ \\",
        r"\midrule",
    ]
    first = True
    for lbl, fname in cross_specs:
        p = outputs_dir / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if not first:
            lines.append(r"\midrule")
        first = False
        rows = []
        for m in ["lssnet_tcn", "spotformer_lite", "kinematic_only_mamba", "vascumamba_base"]:
            if m not in data:
                continue
            rows.append((m, PRETTY_MULTI_NAMES.get(m, m), data[m]["mean"]))
        b_f1 = max((r[2]["f1_me"] for r in rows), default=0.0)
        b_uf1 = max((r[2]["uf1"] for r in rows), default=0.0)
        b_uar = max((r[2]["uar"] for r in rows), default=0.0)
        b_ece = min((r[2]["ece"] for r in rows), default=0.0)
        for m, mlbl, r in rows:
            f1_s = rf"\textbf{{{r['f1_me']:.3f}}}" if abs(r["f1_me"] - b_f1) < 1e-4 else f"{r['f1_me']:.3f}"
            uf1_s = rf"\textbf{{{r['uf1']:.3f}}}" if abs(r["uf1"] - b_uf1) < 1e-4 else f"{r['uf1']:.3f}"
            uar_s = rf"\textbf{{{r['uar']:.3f}}}" if abs(r["uar"] - b_uar) < 1e-4 else f"{r['uar']:.3f}"
            ece_s = rf"\textbf{{{r['ece']:.3f}}}" if abs(r["ece"] - b_ece) < 1e-4 else f"{r['ece']:.3f}"
            lines.append(f"{lbl} & {mlbl} & {f1_s} & {uf1_s} & {uar_s} & {ece_s} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")


def build_meview_table(outputs_dir: Path, out_tex: Path) -> list[dict[str, Any]]:
    vis_p = outputs_dir / "cross_loso_vis_to_meview.json"
    hs_p = outputs_dir / "cross_loso_hs_to_meview.json"
    vis_d = json.loads(vis_p.read_text(encoding="utf-8")) if vis_p.exists() else {}
    hs_d = json.loads(hs_p.read_text(encoding="utf-8")) if hs_p.exists() else {}

    model_order = [
        "lssnet_tcn",
        "htnet_lite",
        "spotformer_lite",
        "diffme_spot_lite",
        "vascular_only_mamba",
        "kinematic_only_mamba",
        "vascumamba_base",
    ]
    rows: list[dict[str, Any]] = []
    for name in model_order:
        within = _load_loso(outputs_dir / f"meview_{name}_loso.json")
        w_f1_all = float(within["aggregate"]["f1_all"]["mean"]) if within else 0.0
        w_uf1 = float(within["aggregate"]["uf1"]["mean"]) if within else 0.0
        v_m = vis_d.get(name, {}).get("mean", {})
        h_m = hs_d.get(name, {}).get("mean", {})
        rows.append(
            {
                "name": name,
                "label": PRETTY_MULTI_NAMES.get(name, name),
                "w_f1_all": w_f1_all,
                "w_uf1": w_uf1,
                "v_f1_me": float(v_m.get("f1_me", 0.0)),
                "v_f1_all": float(v_m.get("f1_all", 0.0)),
                "v_uf1": float(v_m.get("uf1", 0.0)),
                "h_f1_me": float(h_m.get("f1_me", 0.0)),
                "h_f1_all": float(h_m.get("f1_all", 0.0)),
                "h_uf1": float(h_m.get("uf1", 0.0)),
            }
        )

    best = {
        k: max((r[k] for r in rows), default=0.0)
        for k in ["w_f1_all", "w_uf1", "v_f1_me", "v_f1_all", "v_uf1", "h_f1_me", "h_f1_all", "h_uf1"]
    }

    def _b(val: float, key: str) -> str:
        if best[key] > 0.0 and abs(val - best[key]) < 1e-4:
            return rf"\textbf{{{val:.3f}}}"
        return f"{val:.3f}"

    lines = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & \multicolumn{2}{c}{Within-MEVIEW (14-Fold)} & \multicolumn{3}{c}{Zero-Shot $\mathrm{SMIC\text{-}VIS} \to \mathrm{MEVIEW}$} & \multicolumn{3}{c}{Zero-Shot $\mathrm{SMIC\text{-}HS} \to \mathrm{MEVIEW}$} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-9}",
        r" & $\mathrm{F1}_{\mathrm{all}}\uparrow$ & $\mathrm{UF1}\uparrow$ & $\mathrm{F1}_{\mathrm{ME}}\uparrow$ & $\mathrm{F1}_{\mathrm{all}}\uparrow$ & $\mathrm{UF1}\uparrow$ & $\mathrm{F1}_{\mathrm{ME}}\uparrow$ & $\mathrm{F1}_{\mathrm{all}}\uparrow$ & $\mathrm{UF1}\uparrow$ \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['label']} & {_b(r['w_f1_all'], 'w_f1_all')} & {_b(r['w_uf1'], 'w_uf1')} & "
            f"{_b(r['v_f1_me'], 'v_f1_me')} & {_b(r['v_f1_all'], 'v_f1_all')} & {_b(r['v_uf1'], 'v_uf1')} & "
            f"{_b(r['h_f1_me'], 'h_f1_me')} & {_b(r['h_f1_all'], 'h_f1_all')} & {_b(r['h_uf1'], 'h_uf1')} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")
    return rows


def build_complexity_and_parity_tables(outputs_dir: Path, tables_dir: Path) -> dict[str, Any]:
    diag_path = outputs_dir / "tbiom_diagnostics.json"
    diag: dict[str, Any] = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}

    # 1. Complexity & Hardware Efficiency Table
    c_lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Architecture & Params & $T{=}250$ (ms) & $T{=}1000$ (ms) & $T{=}4000$ (ms) & Peak VRAM (MB) \\",
        r"\midrule",
    ]
    for row in diag.get("complexity", []):
        lat = row["latency_ms"]
        vram = row["peak_vram_mb"]["4000"]
        p_k = f"{row['params'] / 1000.0:.1f}K"
        c_lines.append(f"{row['model']} & {p_k} & {lat['250']:.2f} & {lat['1000']:.2f} & {lat['4000']:.2f} & {vram:.1f} \\\\")
    c_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tables_dir / "tbiom_complexity.tex").write_text("\n".join(c_lines), encoding="utf-8")

    # 2. Subject-level Biometric Parity Quartiles Table
    p_lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"SMIC-E Subset & Folds ($N$) & $\mathrm{UF1}$ Med (IQR) & $\mathrm{UF1}$ Mean$\pm$Std & $\mathrm{ECE}$ Med (IQR) & $\mathrm{F1}_{\mathrm{ME}}$ Mean & Modal / FPS \\",
        r"\midrule",
    ]
    for lbl, fname, mod in [
        ("SMIC-E-long", "smic_e_long_vascumamba_loso.json", "RGB 100 fps"),
        ("SMIC-E-HS", "smic_hs_vascumamba_loso.json", "RGB 100 fps"),
        ("SMIC-E-VIS", "smic_vis_vascumamba_base_loso.json", "RGB 25 fps"),
        ("SMIC-E-NIR", "smic_nir_vascumamba_base_loso.json", "NIR 25 fps"),
    ]:
        d = _load_loso(outputs_dir / fname)
        if d is None:
            continue
        flds = d["per_fold"][next(iter(d["per_fold"]))]
        uf1s = np.array([float(x["uf1"]) for x in flds])
        eces = np.array([float(x["ece"]) for x in flds])
        f1s = np.array([float(x["f1_me"]) for x in flds])
        u_q25, u_med, u_q75 = np.percentile(uf1s, [25, 50, 75])
        e_q25, e_med, e_q75 = np.percentile(eces, [25, 50, 75])
        p_lines.append(
            f"{lbl} & {len(flds)} & {u_med:.3f} ({u_q75 - u_q25:.3f}) & {uf1s.mean():.3f}$\\pm${uf1s.std():.2f} & {e_med:.3f} ({e_q75 - e_q25:.3f}) & {f1s.mean():.3f} & {mod} \\\\"
        )
    p_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tables_dir / "tbiom_subject_parity.tex").write_text("\n".join(p_lines), encoding="utf-8")

    # 3. Per-subject supplementary table (all 4 subsets)
    s_lines = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Subject & \multicolumn{2}{c}{SMIC-E-VIS} & \multicolumn{2}{c}{SMIC-E-NIR} & \multicolumn{2}{c}{SMIC-E-HS} & \multicolumn{2}{c}{SMIC-E-long} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}",
        r" & $\mathrm{F1}_{\mathrm{ME}}$ & $\mathrm{UF1}$ & $\mathrm{F1}_{\mathrm{ME}}$ & $\mathrm{UF1}$ & $\mathrm{F1}_{\mathrm{ME}}$ & $\mathrm{UF1}$ & $\mathrm{F1}_{\mathrm{ME}}$ & $\mathrm{UF1}$ \\",
        r"\midrule",
    ]
    maps = {}
    for key, fn in [
        ("vis", "smic_vis_vascumamba_base_loso.json"),
        ("nir", "smic_nir_vascumamba_base_loso.json"),
        ("hs", "smic_hs_vascumamba_loso.json"),
        ("long", "smic_e_long_vascumamba_loso.json"),
    ]:
        d = _load_loso(outputs_dir / fn)
        maps[key] = {f["subject"]: f for f in d["per_fold"][next(iter(d["per_fold"]))]} if d else {}
    for sub in sorted(set().union(*(m.keys() for m in maps.values()))):
        cells = [
            f"{maps[k][sub]['f1_me']:.3f} & {maps[k][sub]['uf1']:.3f}" if sub in maps[k] else "-- & --"
            for k in ("vis", "nir", "hs", "long")
        ]
        s_lines.append(f"{sub} & " + " & ".join(cells) + r" \\")
    s_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tables_dir / "tbiom_per_fold_supp.tex").write_text("\n".join(s_lines), encoding="utf-8")
    return diag


def build_benchmark_figure(
    vis_rows: list[dict[str, Any]],
    nir_rows: list[dict[str, Any]],
    abl_rows: list[dict[str, Any]],
    outputs_dir: Path,
    out_fig: Path,
) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4), constrained_layout=True)

    # (a) SMIC-E-VIS UF1 across genuine distinct models
    vis_rec = [r for r in vis_rows if r["uf1"] > 0.0]
    names_a = [r["name"].replace("_lite", "").replace("_tcn", "").replace("_base", "").replace("_linear", "") for r in vis_rec]
    uf1s_a = [r["uf1"] for r in vis_rec]
    cols_a = ["#009E73" if r["name"] == "vascumamba_base" else "#56B4E9" for r in vis_rec]
    y_a = np.arange(len(names_a))
    axes[0, 0].barh(y_a, uf1s_a, color=cols_a)
    axes[0, 0].set_yticks(y_a)
    axes[0, 0].set_yticklabels(names_a, fontsize=6.8)
    axes[0, 0].set_xlabel(r"Strict 8-Fold LOSO $\mathrm{UF1}\uparrow$" "\n(a) Real 25 fps SMIC-E-VIS (15 Recognizing Architectures)", labelpad=5)
    axes[0, 0].grid(axis="x", alpha=0.25)

    # (b) SMIC-E-NIR 9-model Monochrome Benchmark (F1_ME & ECE)
    if nir_rows:
        names_b = [r["name"].replace("_lite", "").replace("_tcn", "").replace("_base", "") for r in nir_rows]
        x_b = np.arange(len(names_b))
        ax_b2 = axes[0, 1].twinx()
        b1 = axes[0, 1].bar(x_b - 0.18, [r["uf1"] for r in nir_rows], width=0.35, color="#009E73", label=r"$\mathrm{UF1}\uparrow$")
        b2 = ax_b2.bar(x_b + 0.18, [r["ece"] for r in nir_rows], width=0.35, color="#CC79A7", alpha=0.85, label=r"$\mathrm{ECE}\downarrow$")
        axes[0, 1].set_xticks(x_b)
        axes[0, 1].set_xticklabels(names_b, rotation=30, ha="right", fontsize=6.8)
        axes[0, 1].set_ylabel(r"$\mathrm{UF1}\uparrow$", color="#009E73")
        ax_b2.set_ylabel(r"$\mathrm{ECE}\downarrow$", color="#CC79A7")
        axes[0, 1].set_xlabel(r"(b) Real 25 fps SMIC-E-NIR Monochrome Benchmark", labelpad=5)
        axes[0, 1].legend([b1, b2], [r"$\mathrm{UF1}\uparrow$", r"$\mathrm{ECE}\downarrow$"], loc="upper left", fontsize=6.5, frameon=False)

    # (c) SMIC-E-VIS 11-Variant Ablations (UF1 vs FP_ME)
    if abl_rows:
        abl_names = [r["key"].split("_")[0] for r in abl_rows]
        x_c = np.arange(len(abl_names))
        ax_c2 = axes[1, 0].twinx()
        c1 = axes[1, 0].bar(x_c - 0.18, [r["uf1"] for r in abl_rows], width=0.35, color="#0072B2", label=r"$\mathrm{UF1}\uparrow$")
        c2 = ax_c2.bar(x_c + 0.18, [r["fp_me"] for r in abl_rows], width=0.35, color="#D55E00", alpha=0.85, label=r"$\mathrm{FP}_{\mathrm{ME}}\downarrow$")
        axes[1, 0].set_xticks(x_c)
        axes[1, 0].set_xticklabels(abl_names, rotation=30, ha="right", fontsize=6.8)
        axes[1, 0].set_ylim(0.0, 0.62)
        ax_c2.set_ylim(0.0, 16.5)
        axes[1, 0].set_ylabel(r"$\mathrm{UF1}\uparrow$", color="#0072B2")
        ax_c2.set_ylabel(r"False Positives / Fold $\downarrow$", color="#D55E00")
        axes[1, 0].set_xlabel(r"(c) Real SMIC-E-VIS Ablations (MNCFilter & Gating)", labelpad=5)
        axes[1, 0].legend([c1, c2], [r"$\mathrm{UF1}\uparrow$", r"$\mathrm{FP}_{\mathrm{ME}}\downarrow$"], loc="upper center", ncol=2, fontsize=6.8, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)

    # (d) Subject-Disjoint Cross-Spectral & Cross-FPS Transfer (UF1)
    cross_files = [
        (r"VIS$\to$NIR", outputs_dir / "cross_loso_vis_to_nir.json"),
        (r"NIR$\to$VIS", outputs_dir / "cross_loso_nir_to_vis.json"),
        (r"HS$\to$VIS", outputs_dir / "cross_loso_hs_to_vis.json"),
    ]
    c_models = ["lssnet_tcn", "spotformer_lite", "kinematic_only_mamba", "vascumamba_base"]
    c_labels = ["LSSNet", "SpotFormer", "Kin.-Mamba", "VascuMamba"]
    c_colors = ["#E69F00", "#CC79A7", "#56B4E9", "#009E73"]
    x_d = np.arange(len(cross_files))
    w_d = 0.19
    for idx, (cm, clbl, col) in enumerate(zip(c_models, c_labels, c_colors)):
        vals = []
        for _, cp in cross_files:
            if cp.exists():
                cd = json.loads(cp.read_text(encoding="utf-8"))
                vals.append(float(cd.get(cm, {}).get("mean", {}).get("uf1", 0.0)))
            else:
                vals.append(0.0)
        axes[1, 1].bar(x_d + (idx - 1.5) * w_d, vals, width=w_d, color=col, label=clbl)
    axes[1, 1].set_xticks(x_d)
    axes[1, 1].set_xticklabels([cf[0] for cf in cross_files], fontsize=7.5)
    axes[1, 1].set_ylabel(r"Subject-Disjoint $\mathrm{UF1}\uparrow$")
    axes[1, 1].set_xlabel(r"(d) Cross-Spectral & Cross-FPS Generalization", labelpad=6)
    axes[1, 1].grid(axis="y", alpha=0.25)
    axes[1, 1].legend(loc="upper right", fontsize=6.5, frameon=False)

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all genuine IEEE T-BIOM tables & figures.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/tbiom"))
    args = parser.parse_args()

    tables_dir = args.out_dir / "tables"
    vis_rows = build_vis_table(args.outputs_dir, tables_dir / "tbiom_vis_table.tex")
    nir_rows = build_multiset_nir_table(args.outputs_dir, tables_dir / "tbiom_multiset_nir.tex")
    abl_rows = build_ablation_table(args.outputs_dir, tables_dir / "tbiom_ablations.tex")
    build_cross_loso_table(args.outputs_dir, tables_dir / "tbiom_cross_loso.tex")
    meview_rows = build_meview_table(args.outputs_dir, tables_dir / "tbiom_meview_table.tex")
    diag = build_complexity_and_parity_tables(args.outputs_dir, tables_dir)
    _ = diag
    build_benchmark_figure(
        vis_rows, nir_rows, abl_rows, args.outputs_dir, args.out_dir / "figures" / "fig_tbiom_benchmarks.pdf"
    )
    print(
        f"T-BIOM assets generated: {len(vis_rows)} VIS models, {len(nir_rows)} NIR models, "
        f"{len(abl_rows)} ablations, {len(meview_rows)} MEVIEW models."
    )


if __name__ == "__main__":
    main()
