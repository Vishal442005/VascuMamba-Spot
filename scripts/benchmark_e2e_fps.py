"""End-to-end FPS benchmark across heterogeneous frame rates (25/30/100/200 fps) and modalities."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vascumamba_spot.models import VascuMambaConfig, VascuMambaSpot
from vascumamba_spot.preprocessing.landmarks import default_canonical_rois
from vascumamba_spot.preprocessing.optical_strain import extract_au_optical_strain
from vascumamba_spot.preprocessing.rppg_vascular import extract_vascular_features


def benchmark_stream(
    fps: float,
    color_mode: str,
    num_frames: int = 120,
    frame_size: int = 64,
    device: str = "cpu",
) -> dict[str, float | str]:
    """Measure per-stage and end-to-end latency on a synthetic video stream."""
    rng = np.random.default_rng(42)
    kin_masks, vasc_masks = default_canonical_rois(size=frame_size)
    if color_mode == "rgb":
        frames = rng.integers(80, 160, size=(num_frames, frame_size, frame_size, 3), dtype=np.uint8)
    else:
        frames = rng.integers(80, 160, size=(num_frames, frame_size, frame_size), dtype=np.uint8)

    t0 = time.perf_counter()
    x_kin = extract_au_optical_strain(frames, fps=fps, kin_masks=kin_masks)
    t_kin_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    x_phys, _ = extract_vascular_features(frames, fps=fps, vasc_masks=vasc_masks, color_mode=color_mode)
    t_phys_ms = (time.perf_counter() - t1) * 1000.0

    model = VascuMambaSpot(VascuMambaConfig(d_model=64, num_layers=2)).to(device).eval()
    xk_t = torch.from_numpy(x_kin).unsqueeze(0).to(device)
    xp_t = torch.from_numpy(x_phys).unsqueeze(0).to(device)
    has_rgb = torch.tensor([1.0 if color_mode == "rgb" else 0.0], device=device)
    dt_frame = torch.tensor([1.0 / fps], device=device)

    with torch.no_grad():
        _ = model(xk_t, xp_t, has_rgb=has_rgb, dt_frame=dt_frame)
        if device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        _ = model(xk_t, xp_t, has_rgb=has_rgb, dt_frame=dt_frame)
        if device == "cuda":
            torch.cuda.synchronize()
        t_model_ms = (time.perf_counter() - t2) * 1000.0

    total_ms = t_kin_ms + t_phys_ms + t_model_ms
    e2e_fps = (num_frames / total_ms) * 1000.0
    return {
        "sensor_fps": fps,
        "color_mode": color_mode,
        "num_frames": num_frames,
        "frame_size": frame_size,
        "device": device,
        "optical_strain_ms": round(t_kin_ms, 2),
        "vascular_ms": round(t_phys_ms, 2),
        "model_ms": round(t_model_ms, 2),
        "total_ms": round(total_ms, 2),
        "throughput_fps": round(e2e_fps, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end pipeline FPS benchmark.")
    parser.add_argument("--fps-list", nargs="+", type=float, default=[25.0, 30.0, 100.0, 200.0])
    parser.add_argument("--num-frames", type=int, default=120)
    parser.add_argument("--frame-size", type=int, default=64)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/e2e_fps_benchmark.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for fps in args.fps_list:
        mode = "mono" if fps >= 200.0 else "rgb"
        row = benchmark_stream(
            fps=fps,
            color_mode=mode,
            num_frames=args.num_frames,
            frame_size=args.frame_size,
            device=device,
        )
        rows.append(row)
        print(
            f"FPS={fps:5.0f} ({mode:4s}) | Strain: {row['optical_strain_ms']:6.1f}ms | "
            f"Vasc: {row['vascular_ms']:5.1f}ms | Model: {row['model_ms']:5.1f}ms | "
            f"Throughput: {row['throughput_fps']:6.1f} FPS"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
