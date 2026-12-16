# VascuMamba-Spot

**Continuous-Time Autonomic-Gated Neuro-Vascular and Kinematic Selective State-Space Modeling for Untrimmed Micro-Expression Spotting and Recognition**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Vishal442005/VascuMamba-Spot/blob/main/notebooks/VascuMamba_Spot_Colab.ipynb)
[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-blue.svg)](https://github.com/Vishal442005/VascuMamba-Spot/releases/tag/v1.0.0)

> **Project Status:**
> - **Phase A (Architecture, Formal Proofs, Synthetic Audits & Benchmarks):** Complete (`25/25` unit tests passing, Triton GPU scan, E2E FPS & rPPG SNR audits, qualitative blink-vs-ME strips).
> - **Phase B (Real-Dataset LOSO Benchmarks):** **SMIC-E (HS, VIS, NIR) & SMIC-E-long** completed (`16`-fold & `8`-fold strict LOSO on RTX 2050 GPU). `CAS(ME)³`, `CAS(ME)²`, `CASME II`, and `SAMM-LV` pending EULA approval.

---

## Key Capabilities & Theoretical Guarantees
- **Multiplicative Autonomic Gating (Proposition 1):** Continuous physical-time step scaling ($\Delta_t^{\text{phys}} = \frac{\Delta t_f}{0.02} g_t^{\text{eff}} \odot \text{softplus}(\cdot)$) with bounded gate floor $g_{\min} > 0$ preserves gradient flow while exponentially suppressing un-aroused eyeblinks ($O(\epsilon \sigma_{\text{bg}}(\epsilon))$).
- **Illumination & Melanin Invariance (Proposition 2):** Plane-Orthogonal-to-Skin (POS) chrominance projection with sliding temporal normalization cancels first-order specular drift and static melanin baselines.
- **Cross-FPS Discretization Invariance (Proposition 3):** ZOH state transition operators converge at $O(1/f_s)$ across heterogeneous frame rates ($25 / 30 / 100 / 200\text{ fps}$).
- **Dual-Regime Vascular Extractor (`rgb` vs. `mono`/`nir`) + `MNCFilter`:** POS chrominance rPPG for RGB datasets and calibrated BCG intensity fallback ($g_{\min}^{\text{mono}} = 0.50$) for monochrome/NIR sensors, scrubbed by Motion-Orthogonal Adaptive Noise Cancellation.
- **20 Registered Baselines:** Includes `SpotFormer`, `HTNet`, `LSSNet`, `MTSN`, `ME-TST`, `DiffME`, `SLViT`, `VideoMAE-ME`, `MicroMamba`, `AMMSM`, `STSTNet`, `OFF-ApexNet`, `FeatRef`, `MDMO`, and `Bi-WOOF`.
- **Triple SSM Backend:** Numerically verified parity across `pure_torch` (CPU/GPU), `triton_mamba` (fused Triton GPU kernel, no `mamba-ssm` C++ build needed), and `cuda_mamba`.

---

## Verified Synthetic Benchmarks & Audits

### 1. End-to-End Pipeline Throughput (`scripts/benchmark_e2e_fps.py`, 120 frames, 64×64 ROI crop, CPU)
| Sensor FPS | Modality | Optical Strain | Vascular rPPG/BCG | Model Inference | Throughput (FPS) |
|---:|:---:|---:|---:|---:|---:|
| 25 | `rgb` | 128.4 ms | 81.6 ms | 22.2 ms | **516.7 FPS** |
| 30 | `rgb` | 139.8 ms | 64.8 ms | 22.4 ms | **528.6 FPS** |
| 100 | `rgb` | 141.5 ms | 61.0 ms | 16.3 ms | **548.4 FPS** |
| 200 | `mono` | 140.7 ms | 41.4 ms | 18.5 ms | **598.3 FPS** |

### 2. Sequence-Length Scaling (`scripts/benchmark_scaling.py`, Colab Tesla T4, Triton Kernel)
| Sequence Length $T$ | VascuMamba-Spot (Latency / VRAM) | Transformer Baseline (Latency / VRAM) |
|---:|---:|---:|
| 250 | 13.5 ms / 50.2 MB | 3.1 ms / 24.2 MB |
| 500 | 20.6 ms / 78.1 MB | 3.5 ms / 26.4 MB |
| 1000 | 36.4 ms / 135.3 MB | 6.3 ms / 30.8 MB |
| 2000 | 62.6 ms / 251.2 MB | 12.1 ms / 39.7 MB |
| 4000 | 111.7 ms / 472.3 MB | 20.2 ms / 57.8 MB |

### 3. Synthetic Phase I rPPG & Monochrome BCG SNR Audit (`scripts/audit_rppg_snr.py --synthetic-audit`)
| Condition | Estimated HR | SNR (dB) | Status |
|---|---:|---:|:---:|
| RGB POS (0.0 px jitter) | 75.0 BPM | 12.88 dB | Pass ($\ge 8\text{ dB}$) |
| RGB POS (0.5 px jitter) | 75.0 BPM | 12.35 dB | Pass ($\ge 8\text{ dB}$) |
| RGB POS (1.5 px jitter) | 75.0 BPM | 8.66 dB | Pass ($\ge 8\text{ dB}$) |
| RGB POS (3.0 px jitter) | 75.0 BPM | 1.25 dB | Degraded (high motion) |
| Monochrome / NIR BCG Fallback | 75.0 BPM | 12.32 dB | Non-degenerate |

---

## Real-Dataset LOSO Benchmark Results (SMIC-E)

### 1. Head-to-Head Comparison (Strict Subject-Disjoint LOSO, 3-Class, 12 Epochs, RTX 2050 GPU)
| Dataset | Method | $\text{F1}_{\text{ME}}\uparrow$ | $\text{UF1}\uparrow$ | $\text{UAR}\uparrow$ | $\text{ECE}\downarrow$ |
|---|---|---:|---:|---:|---:|
| `SMIC-E-HS` (100 fps, 16 folds) | `SpotFormer-Lite` | 0.003 | 0.158 | 0.266 | 0.382 |
| `SMIC-E-HS` (100 fps, 16 folds) | `HTNet-Lite` | 0.066 | 0.232 | 0.251 | 0.333 |
| `SMIC-E-HS` (100 fps, 16 folds) | `LSSNet-TCN` | 0.106 | **0.261** | **0.380** | 0.305 |
| `SMIC-E-HS` (100 fps, 16 folds) | **VascuMamba-Spot (Ours)** | **0.179** | 0.210 | 0.270 | **0.225** |
| `SMIC-E-VIS` (25 fps, 8 folds) | `SpotFormer-Lite` | 0.000 | 0.129 | 0.306 | 0.511 |
| `SMIC-E-VIS` (25 fps, 8 folds) | `LSSNet-TCN` | 0.000 | 0.135 | 0.229 | 0.351 |
| `SMIC-E-VIS` (25 fps, 8 folds) | `HTNet-Lite` | 0.000 | 0.197 | 0.238 | 0.351 |
| `SMIC-E-VIS` (25 fps, 8 folds) | **VascuMamba-Spot (RGB)** | **0.007** | **0.359** | **0.494** | **0.201** |
| `SMIC-E-NIR` (25 fps, 8 folds) | **VascuMamba-Spot (NIR)** | **0.007** | 0.322 | 0.432 | 0.216 |

### 2. Real-Data Ablations (`SMIC-E-VIS`, 8-Fold LOSO)
| Variant | $\text{F1}_{\text{ME}}\uparrow$ | $\text{FP}_{\text{ME}}\downarrow$ | $\text{UF1}\uparrow$ | $\text{ECE}\downarrow$ |
|---|---:|---:|---:|---:|
| `ABL8` (No `MNCFilter`) | 0.000 | **1.25** | 0.135 | 0.262 |
| `ABL1` (Kinematic-Only) | 0.000 | -- | 0.283 | -- |
| `ABL3a` (Additive Gate) | 0.000 | 14.13 | **0.387** | 0.232 |
| **Full VascuMamba (Multiplicative)** | **0.007** | 9.38 | 0.359 | **0.201** |

### 3. Real-Data Phase I rPPG SNR Audit (`scripts/audit_rppg_snr.py`)
| Subset | Videos | FPS | Mean POS SNR |
|---|---:|---:|---:|
| `SMIC-E-HS` (raw) | 157 | 100 | **0.80 dB** |
| `SMIC-E-long` (cropped) | 162 | 100 | **0.40 dB** |
| `SMIC-E-VIS` (raw, ~5.9s) | 71 | 25 | **-4.71 dB** |

### 4. Remaining Datasets (Pending EULA Approval)
| Dataset | Task | Color Mode | Status |
|---|---|---|---|
| `CAS(ME)³` | Spotting + Rec + BIOPAC | RGB-D (30 fps) | *Pending EULA approval* |
| `CAS(ME)²` | Spotting + Rec | RGB (30 fps) | *Pending EULA approval* |
| `SAMM-LV` | Untrimmed Spotting | Mono (200 fps) | *Pending EULA approval* |
| `CASME II` | Clipped Recognition | RGB (200 fps) | *Pending EULA approval* |

---

## Installation

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
ruff check src tests scripts
```

Or build via Docker:
```bash
docker build -t vascumamba-spot:latest .
```

## Quick Out-of-the-Box Verification (No External Datasets Required)
```bash
python scripts/demo_infer.py --out-dir outputs/demo
python scripts/generate_teaser_demo.py --out-fig paper/figures/fig1_teaser.pdf
python scripts/generate_failure_cases.py --out-fig paper/figures/fig3_failure_cases.pdf
python scripts/benchmark_scaling.py --lengths 250 500 1000 2000 4000
python scripts/benchmark_e2e_fps.py --out-json outputs/e2e_fps_benchmark.json
python scripts/audit_rppg_snr.py --synthetic-audit --out-report outputs/phase1_rppg_audit.json
```

## Full Dataset Reproduction Pipeline (Once EULA Datasets Are Downloaded)
1. **Prepare Subject-Disjoint Manifests:**
   ```bash
   python scripts/prepare_manifests.py --dataset casme3 --data-root /path/to/CASME3 --out-manifest data/casme3.jsonl
   ```
2. **Extract Stabilized Dual-Stream Features & Run Phase I SNR/BIOPAC Audit:**
   ```bash
   python scripts/extract_features.py --manifest data/casme3.jsonl --out-cache cache/casme3.h5
   python scripts/audit_rppg_snr.py --manifest data/casme3.jsonl --cache cache/casme3.h5
   ```
3. **Optional 4M-Frame Neuro-Vascular SSL Pretraining:**
   ```bash
   python scripts/pretrain_ssl.py --manifest data/casme3_unlabeled.jsonl --cache cache/casme3_unlabeled.h5 --out-ckpt checkpoints/ssl_backbone.pt
   ```
4. **Run LOSO Benchmarks, Baselines, Ablations & Automated LaTeX Tables:**
   ```bash
   python scripts/train_loso.py --manifest data/casme3.jsonl --cache cache/casme3.h5 --ssl-ckpt checkpoints/ssl_backbone.pt --seeds 42 101 2026 --out-json outputs/casme3_loso.json
   python scripts/run_ablations.py --manifest data/casme3.jsonl --cache cache/casme3.h5 --out-json outputs/casme3_ablations.json
   python scripts/generate_paper_assets.py --ablation-json outputs/casme3_ablations.json --out-tex paper/tables/ablation_table.tex
   ```

## Citation
See [CITATION.bib](CITATION.bib).
