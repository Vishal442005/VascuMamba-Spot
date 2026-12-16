# Ethics, Data Availability, and SMIC License Compliance

1. **Human Subjects & Dataset License Compliance:**
   All real-video experiments use the Spontaneous Micro-expression Database (`SMIC-E` and `SMIC-E-long`, Center for Machine Vision and Signal Analysis, University of Oulu) under signed academic License Agreement `v.25.02.2022`. No raw video frames or derived biometric caches are redistributed. Per Section 2.D of the License Agreement, the pixel-level walkthrough figure (`fig_pixel_walkthrough.pdf`) uses only consented **Subject 01** (`s01_01`), stripped of any personal metadata or institutional identifiers. Per Section 4, all required citations (`Li et al., FG 2013`, `Li et al., IEEE TAFFC 2018`, `Tran et al., Neurocomputing 2021`) are included, and an electronic copy of the published manuscript will be sent to `xiaobai.li@oulu.fi`.

2. **Code & Reproducibility Availability:**
   All source code, exact random-seed configurations, baseline implementations, unit tests (`25/25` passing), and LaTeX table-generation scripts are publicly released under the MIT License at:
   https://github.com/Vishal442005/VascuMamba-Spot (release tag `v1.3.0`).

3. **AI-Assisted Writing & Verification Statement:**
   All empirical tables, statistical tests (paired Wilcoxon signed-rank with Holm–Bonferroni correction), and figures in the manuscript are generated programmatically from actual `.json` experiment outputs and `.h5` feature caches via `scripts/build_neurocomputing_assets.py` without synthetic or hardcoded empirical substitutions.
