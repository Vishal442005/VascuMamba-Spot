"""Dataset-specific annotation parsers producing canonical VideoRecord manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from vascumamba_spot.data.manifests import (
    ColorMode,
    ExpressionAnnotation,
    VideoRecord,
    map_emotion_3cls,
)

VIDEO_EXTS = (".avi", ".mp4", ".mkv", ".mov")


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if pd.isna(val):
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _count_frames(path: Path) -> int:
    """Count video frames if video file exists, or image files if frame directory."""
    if path.is_dir():
        return sum(1 for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if path.is_file():
        import cv2

        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return max(0, n)
    return 0


def _find_video_or_frame_dir(root: Path, candidates: list[str]) -> Path | None:
    for rel in candidates:
        base = root / rel
        if base.is_dir():
            return base
        for ext in VIDEO_EXTS:
            cand = base.with_suffix(ext)
            if cand.is_file():
                return cand
    return None


def parse_casme2(root_dir: str | Path) -> list[VideoRecord]:
    """Parse CASME II (200 fps RGB clipped dataset) from standard coding spreadsheet."""
    root = Path(root_dir)
    coding_files = list(root.glob("CASME2-coding*.xlsx")) + list(root.glob("CASME2-coding*.csv"))
    if not coding_files:
        raise FileNotFoundError(f"Could not find CASME2-coding*.xlsx/csv under {root}")
    df = pd.read_excel(coding_files[0]) if coding_files[0].suffix == ".xlsx" else pd.read_csv(coding_files[0])

    records: list[VideoRecord] = []
    for _, row in df.iterrows():
        sub = f"sub{int(row['Subject']):02d}"
        ep = str(row["Filename"]).strip()
        vpath = _find_video_or_frame_dir(root, [f"CASME2_RAW_selected/{sub}/{ep}", f"Cropped/{sub}/{ep}", f"{sub}/{ep}"])
        if vpath is None:
            continue
        onset = _safe_int(row.get("OnsetFrame", 1))
        apex = _safe_int(row.get("ApexFrame", (onset + _safe_int(row.get("OffsetFrame", onset + 20))) // 2))
        offset = _safe_int(row.get("OffsetFrame", onset + 40))
        emo = str(row.get("Estimated Emotion", "others")).strip().lower()
        aus = tuple(str(row.get("Action Units", "")).split("+")) if pd.notna(row.get("Action Units")) else ()
        ann = ExpressionAnnotation(
            onset=max(0, onset - 1),
            apex=max(0, apex - 1),
            offset=max(0, offset - 1),
            expr_type="ME",
            emotion_raw=emo,
            emotion_3cls=map_emotion_3cls(emo),
            au_list=tuple(a.strip() for a in aus if a.strip()),
        )
        records.append(
            VideoRecord(
                video_id=f"casme2_{sub}_{ep}",
                dataset="casme2",
                subject_id=sub,
                color_mode="rgb",
                fps=200.0,
                num_frames=_count_frames(vpath),
                video_path=str(vpath),
                annotations=(ann,),
            )
        )
    return records


def parse_untrimmed_spreadsheet(
    root_dir: str | Path,
    dataset_name: str,
    coding_glob: str,
    fps: float,
    color_mode: ColorMode,
) -> list[VideoRecord]:
    """Generic parser for untrimmed datasets (CAS(ME)^2, CAS(ME)^3, SAMM-LV)."""
    root = Path(root_dir)
    coding_files = list(root.rglob(coding_glob))
    if not coding_files:
        raise FileNotFoundError(f"Could not find annotation table matching {coding_glob} under {root}")
    cf = coding_files[0]
    df = pd.read_excel(cf) if cf.suffix in {".xlsx", ".xls"} else pd.read_csv(cf)

    grouped: dict[tuple[str, str], list[ExpressionAnnotation]] = {}
    for _, row in df.iterrows():
        sub = str(row.get("Subject", row.get("subject", "unknown"))).strip()
        vid = str(row.get("Filename", row.get("Video", row.get("video_id", "")))).strip()
        if not vid:
            continue
        onset = _safe_int(row.get("Onset", row.get("OnsetFrame", 0)))
        apex = _safe_int(row.get("Apex", row.get("ApexFrame", onset)))
        offset = _safe_int(row.get("Offset", row.get("OffsetFrame", onset + 10)))
        etype_raw = str(row.get("Type", row.get("type", "me"))).lower()
        expr_type = "MaE" if "macro" in etype_raw or "mae" in etype_raw else "ME"
        emo = str(row.get("Emotion", row.get("Estimated Emotion", "others"))).strip().lower()
        ann = ExpressionAnnotation(
            onset=max(0, onset),
            apex=max(0, apex),
            offset=max(onset + 1, offset),
            expr_type=expr_type,
            emotion_raw=emo,
            emotion_3cls=map_emotion_3cls(emo),
        )
        grouped.setdefault((sub, vid), []).append(ann)

    records: list[VideoRecord] = []
    for (sub, vid), anns in sorted(grouped.items()):
        vpath = _find_video_or_frame_dir(root, [f"{sub}/{vid}", f"rawvideo/{sub}/{vid}", vid])
        if vpath is None:
            continue
        biopac_cand = root / "biopac" / sub / f"{vid}.mat"
        records.append(
            VideoRecord(
                video_id=f"{dataset_name}_{sub}_{vid}",
                dataset=dataset_name,
                subject_id=sub,
                color_mode=color_mode,
                fps=fps,
                num_frames=_count_frames(vpath),
                video_path=str(vpath),
                annotations=tuple(sorted(anns, key=lambda a: a.onset)),
                biopac_path=str(biopac_cand) if biopac_cand.exists() else None,
            )
        )
    return records


def parse_samm(root_dir: str | Path, fps: float = 200.0) -> list[VideoRecord]:
    """Parse clipped SAMM (200 fps monochrome) from SAMM_Micro_FACS_Codes*.xlsx/csv."""
    root = Path(root_dir)
    coding_files = list(root.rglob("SAMM_Micro_FACS_Codes*.xlsx")) + list(
        root.rglob("SAMM_Micro_FACS_Codes*.csv")
    )
    if not coding_files:
        raise FileNotFoundError(f"Could not find SAMM_Micro_FACS_Codes*.xlsx/csv under {root}")
    cf = coding_files[0]
    df = pd.read_excel(cf, header=13) if cf.suffix == ".xlsx" else pd.read_csv(cf)
    if "Subject" not in df.columns and cf.suffix == ".xlsx":
        df = pd.read_excel(cf)

    records: list[VideoRecord] = []
    for _, row in df.iterrows():
        sub = str(row.get("Subject", "")).strip().zfill(3)
        ep = str(row.get("Filename", "")).strip()
        if not ep or sub == "000":
            continue
        vpath = _find_video_or_frame_dir(root, [f"{sub}/{ep}", f"SAMM/{sub}/{ep}"])
        if vpath is None:
            continue
        onset = _safe_int(row.get("Onset Frame", row.get("Onset", 0)))
        apex = _safe_int(row.get("Apex Frame", row.get("Apex", onset)))
        offset = _safe_int(row.get("Offset Frame", row.get("Offset", onset + 20)))
        emo = str(row.get("Estimated Emotion", "others")).strip().lower()
        aus = tuple(str(row.get("Action Units", "")).split("+")) if pd.notna(row.get("Action Units")) else ()
        ann = ExpressionAnnotation(
            onset=max(0, onset),
            apex=max(0, apex),
            offset=max(onset + 1, offset),
            expr_type="ME",
            emotion_raw=emo,
            emotion_3cls=map_emotion_3cls(emo),
            au_list=tuple(a.strip() for a in aus if a.strip()),
        )
        records.append(
            VideoRecord(
                video_id=f"samm_{sub}_{ep}",
                dataset="samm",
                subject_id=sub,
                color_mode="mono",
                fps=fps,
                num_frames=_count_frames(vpath),
                video_path=str(vpath),
                annotations=(ann,),
            )
        )
    return records


def parse_smic(root_dir: str | Path, sensor: str = "hs") -> list[VideoRecord]:
    """Parse SMIC or SMIC-E subset ('hs'=100fps RGB, 'vis'=25fps RGB, 'nir'=25fps NIR)."""
    sensor_l = sensor.lower()
    if sensor_l not in {"hs", "vis", "nir"}:
        raise ValueError(f"Unsupported SMIC sensor: {sensor}")
    fps = 100.0 if sensor_l == "hs" else 25.0
    color_mode: ColorMode = "nir" if sensor_l == "nir" else "rgb"

    root = Path(root_dir)
    # 1. Check for SMIC-E annotation spreadsheet first
    ann_patterns = {
        "hs": ["*HS*annotation*.xlsx", "HS_long/*annotation*.xlsx"],
        "vis": ["*VIS*annotation*.xlsx", "VIS_long/*annotation*.xlsx"],
        "nir": ["*NIR*annotation*.xlsx", "NIR_long/*annotation*.xlsx"],
    }[sensor_l]
    ann_files: list[Path] = []
    for pat in ann_patterns:
        ann_files.extend(sorted(root.rglob(pat)))

    if ann_files:
        df = pd.read_excel(ann_files[0])
        records: list[VideoRecord] = []
        for _, row in df.iterrows():
            sub_val = _safe_int(row.get("Subject", 0))
            sub = f"s{sub_val:02d}" if sub_val > 0 else str(row.get("Subject", "")).strip()
            fname = str(row.get("Filename", "")).strip()
            if not fname:
                continue
            emo = str(row.get("Emotion", "others")).strip().lower()
            sensor_candidates = {
                "hs": [
                    f"HS_long/SMIC-HS-E/{sub}/{fname}",
                    f"SMIC-HS-E/{sub}/{fname}",
                    f"HS/{sub}/{fname}",
                ],
                "vis": [
                    f"VIS_long/SMIC_VIS_E/VIS/{sub}/{fname}",
                    f"SMIC_VIS_E/VIS/{sub}/{fname}",
                    f"VIS/{sub}/{fname}",
                ],
                "nir": [
                    f"NIR_long/SMIC-NIR-E/NIR/{sub}/{fname}",
                    f"SMIC-NIR-E/NIR/{sub}/{fname}",
                    f"NIR/{sub}/{fname}",
                ],
            }[sensor_l]
            vpath = _find_video_or_frame_dir(
                root,
                sensor_candidates + [f"{sub}/{fname}", fname],
            )
            if vpath is None:
                continue
            n_frames = _count_frames(vpath)
            if n_frames < 2:
                continue
            first_col = "FirstF NIR" if sensor_l == "nir" and "FirstF NIR" in df.columns else "FirstF"
            first_f = _safe_int(row.get(first_col, 0))

            col_pairs = (
                [("OnsetF NIR", "OffsetF NIR"), ("2OnsetF NIR", "2Offset NIR")]
                if sensor_l == "nir" and "OnsetF NIR" in df.columns
                else [("OnsetF", "OffsetF"), ("Onset2F", "Offset2F"), ("Onset3F", "Offset3F")]
            )
            anns: list[ExpressionAnnotation] = []
            for on_c, off_c in col_pairs:
                if on_c not in df.columns or off_c not in df.columns:
                    continue
                on_v, off_v = row.get(on_c), row.get(off_c)
                if pd.isna(on_v) or pd.isna(off_v):
                    continue
                local_on = max(0, min(n_frames - 1, int(round(float(on_v))) - first_f))
                local_off = max(local_on, min(n_frames - 1, int(round(float(off_v))) - first_f))
                anns.append(
                    ExpressionAnnotation(
                        onset=local_on,
                        apex=(local_on + local_off) // 2,
                        offset=local_off,
                        expr_type="ME",
                        emotion_raw=emo,
                        emotion_3cls=map_emotion_3cls(emo),
                    )
                )
            if not anns:
                continue
            records.append(
                VideoRecord(
                    video_id=f"smic_{sensor_l}_{sub}_{fname}",
                    dataset=f"smic_{sensor_l}",
                    subject_id=sub,
                    color_mode=color_mode,
                    fps=fps,
                    num_frames=n_frames,
                    video_path=str(vpath),
                    annotations=tuple(anns),
                )
            )
        if records:
            return records

    # 2. Fallback: clipped SMIC folder structure (*/micro/{emotion}/*)
    sub_root = root / sensor_l.upper() if (root / sensor_l.upper()).exists() else root
    records = []

    for emo_dir_name in ("negative", "positive", "surprise"):
        for clip_dir in sorted(sub_root.rglob(f"*/micro/{emo_dir_name}/*")):
            if not clip_dir.is_dir():
                continue
            sub = clip_dir.parents[2].name
            n_frames = _count_frames(clip_dir)
            if n_frames < 2:
                continue
            ann = ExpressionAnnotation(
                onset=0,
                apex=n_frames // 2,
                offset=n_frames - 1,
                expr_type="ME",
                emotion_raw=emo_dir_name,
                emotion_3cls=emo_dir_name,
            )
            records.append(
                VideoRecord(
                    video_id=f"smic_{sensor_l}_{sub}_{clip_dir.name}",
                    dataset=f"smic_{sensor_l}",
                    subject_id=sub,
                    color_mode=color_mode,
                    fps=fps,
                    num_frames=n_frames,
                    video_path=str(clip_dir),
                    annotations=(ann,),
                )
            )
    return records


def parse_smic_e_long(root_dir: str | Path, fps: float = 100.0) -> list[VideoRecord]:
    """Parse SMIC-E-long (100 fps RGB untrimmed spotting benchmark) with SMIC_HS_E_spotting.xlsx."""
    root = Path(root_dir)
    xlsx_files = list(root.rglob("SMIC_HS_E_spotting.xlsx"))
    if not xlsx_files:
        raise FileNotFoundError(f"Could not find SMIC_HS_E_spotting.xlsx under {root}")
    df = pd.read_excel(xlsx_files[0])

    type_map = {"po": "positive", "ne": "negative", "sur": "surprise"}
    records: list[VideoRecord] = []

    for _, row in df.iterrows():
        vname = str(row.get("video_name", "")).strip()
        if not vname:
            continue
        sub_num = _safe_int(row.get("subject", 0))
        sub = f"s{sub_num:02d}" if sub_num > 0 else vname.split("_")[0]

        vpath = _find_video_or_frame_dir(root, [f"SMIC_crop/{sub}/{vname}", f"{sub}/{vname}", vname])
        if vpath is None:
            continue

        n_frames = _count_frames(vpath)
        if n_frames < 2:
            continue
        start_frame = _safe_int(row.get("StartFrame", 0))

        anns: list[ExpressionAnnotation] = []
        for idx in range(6):
            suffix = "" if idx == 0 else f".{idx}"
            onset_val = row.get(f"onset{suffix}")
            offset_val = row.get(f"offset{suffix}")
            me_type_val = row.get(f"ME Type{suffix}")
            if pd.isna(onset_val) or pd.isna(offset_val):
                continue
            local_on = max(0, min(n_frames - 1, int(round(float(onset_val))) - start_frame))
            local_off = max(local_on, min(n_frames - 1, int(round(float(offset_val))) - start_frame))
            local_ap = (local_on + local_off) // 2

            raw_str = str(me_type_val).lower() if not pd.isna(me_type_val) else "others"
            emo = "others"
            for tok, mapped in type_map.items():
                if f"_{tok}_" in raw_str or raw_str.endswith(f"_{tok}") or raw_str == tok:
                    emo = mapped
                    break

            anns.append(
                ExpressionAnnotation(
                    onset=local_on,
                    apex=local_ap,
                    offset=local_off,
                    expr_type="ME",
                    emotion_raw=emo,
                    emotion_3cls=emo if emo in {"positive", "negative", "surprise"} else "others",
                )
            )

        records.append(
            VideoRecord(
                video_id=f"smic_e_long_{vname}",
                dataset="smic_e_long",
                subject_id=sub,
                color_mode="rgb",
                fps=fps,
                num_frames=n_frames,
                video_path=str(vpath),
                annotations=tuple(anns),
            )
        )
    return records


def parse_mmew(root_dir: str | Path, fps: float = 90.0) -> list[VideoRecord]:
    """Parse MMEW (90 fps RGB) clipped micro-expression benchmark."""
    root = Path(root_dir)
    coding_files = list(root.rglob("MMEW_Micro*.xlsx")) + list(root.rglob("MMEW_Micro*.csv"))
    if not coding_files:
        raise FileNotFoundError(f"Could not find MMEW_Micro*.xlsx/csv under {root}")
    cf = coding_files[0]
    df = pd.read_excel(cf) if cf.suffix == ".xlsx" else pd.read_csv(cf)

    records: list[VideoRecord] = []
    for _, row in df.iterrows():
        sub = str(row.get("Subject", "unknown")).strip()
        ep = str(row.get("Filename", "")).strip()
        emo = str(row.get("Estimated Emotion", "others")).strip().lower()
        vpath = _find_video_or_frame_dir(root, [f"Micro_Expression/{emo}/{ep}", f"{sub}/{ep}", ep])
        if vpath is None:
            continue
        onset = _safe_int(row.get("OnsetFrame", 1))
        apex = _safe_int(row.get("ApexFrame", onset + 10))
        offset = _safe_int(row.get("OffsetFrame", onset + 25))
        ann = ExpressionAnnotation(
            onset=max(0, onset - 1),
            apex=max(0, apex - 1),
            offset=max(onset, offset - 1),
            expr_type="ME",
            emotion_raw=emo,
            emotion_3cls=map_emotion_3cls(emo),
        )
        records.append(
            VideoRecord(
                video_id=f"mmew_{sub}_{ep}",
                dataset="mmew",
                subject_id=sub,
                color_mode="rgb",
                fps=fps,
                num_frames=_count_frames(vpath),
                video_path=str(vpath),
                annotations=(ann,),
            )
        )
    return records


def parse_casme3_unlabeled(root_dir: str | Path, fps: float = 30.0) -> list[VideoRecord]:
    """Parse unlabeled CAS(ME)^3 videos for strictly self-supervised neuro-vascular pretraining."""
    root = Path(root_dir)
    unlabeled_dir = root / "unlabeled"
    if not unlabeled_dir.exists():
        raise FileNotFoundError(f"Expected unlabeled directory under {root}")

    records: list[VideoRecord] = []
    for p in sorted(unlabeled_dir.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        sub = p.parent.name
        records.append(
            VideoRecord(
                video_id=f"casme3_unlabeled_{sub}_{p.stem}",
                dataset="casme3_unlabeled",
                subject_id=sub,
                color_mode="rgb",
                fps=fps,
                num_frames=_count_frames(p),
                video_path=str(p),
                annotations=(),
            )
        )
    return records


def _normalize_meview_emotion(raw_emo: Any) -> str:
    if pd.isna(raw_emo):
        return ""
    tok = str(raw_emo).strip().lower().replace("?", "")
    tok = {"comtempt": "contempt", "contempt/disgust": "disgust"}.get(tok, tok)
    return tok


def parse_meview(root_dir: str | Path, fps: float = 30.0) -> list[VideoRecord]:
    """Parse MEVIEW in-the-wild dataset using MEVIEW_v2 refined onset/offsets + hard non-ME distractors."""
    root = Path(root_dir)
    xls_matches = list(root.rglob("Micros_dataset.xls*"))
    if not xls_matches:
        raise FileNotFoundError(f"Could not find Micros_dataset.xls under {root}")
    df_orig = pd.read_excel(xls_matches[0])

    v2_matches = list(root.rglob("MEVIEW_v2.xlsx"))
    v2_intervals: dict[tuple[int, int], tuple[int, int, str]] = {}
    if v2_matches:
        df_v2 = pd.read_excel(v2_matches[0], header=1)
        for _, r in df_v2.iterrows():
            sub_id = _safe_int(r.get("Subject"))
            cid = _safe_int(r.get("ID"))
            on_v = _safe_int(r.get("Onset.3"), _safe_int(r.get("Onset")))
            off_v = _safe_int(r.get("Offset.3"), _safe_int(r.get("Offset")))
            emo_v = _normalize_meview_emotion(r.get("Emotion"))
            if sub_id > 0 and cid > 0 and on_v > 0 and off_v >= on_v and emo_v:
                v2_intervals[(sub_id, cid)] = (on_v, off_v, emo_v)

    distractor_notes = {
        "no emotion",
        "no microexpression, neutral face, blinking",
        "speaking",
        "macroexpression",
        "smile, but not a microexpression",
        "not microexpression",
    }

    # Group verified ME intervals and explicit non-ME distractors across the 14 MEVIEW_v2 subjects
    valid_subs = {s for s, _ in v2_intervals} if v2_intervals else set()
    clip_rows: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for _, r in df_orig.iterrows():
        sub_id = _safe_int(r.get("Subject"))
        cid = _safe_int(r.get("ID"))
        if valid_subs and sub_id not in valid_subs:
            continue
        clip_rows.setdefault((sub_id, cid), []).append(dict(r))

    records: list[VideoRecord] = []
    for (sub_id, cid), rows in sorted(clip_rows.items()):
        sub_str = f"sub{sub_id:02d}"
        vname = f"{sub_str}-{cid}"
        vpath = _find_video_or_frame_dir(
            root,
            [
                f"me_cuts/me-cuts/cuts/{vname}",
                f"me-cuts/cuts/{vname}",
                f"cuts/{vname}",
                vname,
            ],
        )
        if vpath is None:
            continue
        n_frames = _count_frames(vpath)
        if n_frames < 2:
            continue

        note_str = str(rows[0].get("Note", "")).strip().lower() if pd.notna(rows[0].get("Note")) else ""
        anns: list[ExpressionAnnotation] = []
        if (sub_id, cid) in v2_intervals:
            on1, off1, emo1 = v2_intervals[(sub_id, cid)]
            on_idx = max(0, min(n_frames - 1, on1 - 1))
            off_idx = max(on_idx, min(n_frames - 1, off1 - 1))
            anns.append(
                ExpressionAnnotation(
                    onset=on_idx,
                    apex=(on_idx + off_idx) // 2,
                    offset=off_idx,
                    expr_type="ME",
                    emotion_raw=emo1,
                    emotion_3cls=map_emotion_3cls(emo1),
                )
            )
            # Include extra non-overlapping annotations on multi-ME clip (e.g., sub10-1)
            for extra_r in rows[1:]:
                eo_on = _safe_int(extra_r.get("StartFrame"))
                eo_off = _safe_int(extra_r.get("EndFrame"))
                eo_emo = _normalize_meview_emotion(extra_r.get("Emotion"))
                if eo_on > 0 and eo_off >= eo_on and eo_emo:
                    e_on = max(0, min(n_frames - 1, eo_on - 1))
                    e_off = max(e_on, min(n_frames - 1, eo_off - 1))
                    anns.append(
                        ExpressionAnnotation(
                            onset=e_on,
                            apex=(e_on + e_off) // 2,
                            offset=e_off,
                            expr_type="ME",
                            emotion_raw=eo_emo,
                            emotion_3cls=map_emotion_3cls(eo_emo),
                        )
                    )
        elif note_str in distractor_notes:
            anns = []
        else:
            continue

        records.append(
            VideoRecord(
                video_id=f"meview_{sub_str}_{cid}",
                dataset="meview",
                subject_id=sub_str,
                color_mode="rgb",
                fps=fps,
                num_frames=n_frames,
                video_path=str(vpath),
                annotations=tuple(anns),
            )
        )
    return records


def build_composite_megc_3cls(manifests: list[list[VideoRecord]]) -> list[VideoRecord]:
    """Merge multiple dataset manifests into a composite MEGC 3-class benchmark (neg/pos/surprise)."""
    merged: list[VideoRecord] = []
    for ds_records in manifests:
        for rec in ds_records:
            kept_anns = tuple(
                ExpressionAnnotation(
                    onset=a.onset,
                    apex=a.apex,
                    offset=a.offset,
                    expr_type=a.expr_type,
                    emotion_raw=a.emotion_3cls,
                    emotion_3cls=a.emotion_3cls,
                    au_list=a.au_list,
                )
                for a in rec.annotations
                if a.emotion_3cls is not None
            )
            if not kept_anns:
                continue
            merged.append(
                VideoRecord(
                    video_id=rec.video_id,
                    dataset="megc_composite",
                    subject_id=f"{rec.dataset}_{rec.subject_id}",
                    color_mode=rec.color_mode,
                    fps=rec.fps,
                    num_frames=rec.num_frames,
                    video_path=rec.video_path,
                    annotations=kept_anns,
                    biopac_path=rec.biopac_path,
                )
            )
    return merged
