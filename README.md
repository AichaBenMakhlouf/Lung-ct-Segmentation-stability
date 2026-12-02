# Training Stability and Architecture Comparison in Deep Learning-Based Lung CT Segmentation

Repository: https://github.com/AichaBenMakhlouf/Lung-ct-Segmentation-stability

## Description

Lung segmentation results in CT can change from one training run to the next, especially with small
datasets. This repository contains the complete pipeline used in the study to measure that
variability and to compare four segmentation networks under the same conditions. A single script,
`run_all_experiments.py`, runs all of the following:

1. **Data preparation:** extracts 267 lung slices from the ten COVID-19-CT-Seg volumes that are
   stored in Hounsfield units, then runs a near-duplicate check.
2. **Baseline variability:** trains ResUNet++ with a literal batch of 10 (8 seeds) and with gradient
   accumulation (micro-batches of 4, three per optimizer step; 20 seeds).
3. **Progressive protocol, arms A–D (12 matched seeds):**
   - A: the baseline.
   - B: adds best-epoch model selection and decision-threshold tuning.
   - C: adds lung-window HU scaling.
   - D: adds augmentation, a cosine learning-rate schedule, longer training and early stopping.
4. **Architecture benchmark (5 seeds each):** U-Net, Attention U-Net, ResU-Net and ResUNet++ under
   the stabilized protocol.
5. **Residual-error analysis:** per-image Dice against lung area fraction, mean lung attenuation and
   slice position.
6. **Split sensitivity:** random-slice, Z-blocked (K = 4) and leave-one-patient-out splits for U-Net
   and ResUNet++.
7. **Statistics, tables and Figures 4–13** of the article. Figures 1–3 are concept diagrams and are
   not produced by the code.

In total the script performs 141 training runs.

## Dataset information

- **Name:** COVID-19 CT Lung and Infection Segmentation Dataset (COVID-19-CT-Seg), version 1.0.
- **DOI:** https://doi.org/10.5281/zenodo.3757476 (record: https://zenodo.org/records/3757476).
- **Reference publication:** Ma J. et al. (2021). Toward data-efficient learning: a benchmark for
  COVID-19 CT lung and infection segmentation. *Medical Physics* 48(3):1197–1210.
  https://doi.org/10.1002/mp.14676
- **Content:** 20 chest CT volumes (NIfTI) of COVID-19 patients, with left-lung, right-lung and
  infection masks.
- **Files needed:** `COVID-19-CT-Seg_20cases.zip` (CT volumes) and `Lung_Mask.zip` (lung masks).
- **Subset used:** the ten `coronacases_*` volumes, which are stored in Hounsfield units (512 × 512
  slices).
  - 267 axial slices containing lung are extracted: 26–27 per volume, evenly spaced over the lung
    extent. The selection is deterministic.
  - Left and right lung labels are merged into one binary mask. Infection masks are not used.
- **Licence:** the Zenodo record is released under CC BY 4.0, and the dataset authors state that the
  source scans and annotations are CC BY-NC-SA. Use the data for non-commercial research only, with
  attribution.
- **The CT data is not redistributed in this repository.** The script reads it from a folder you
  provide, or downloads the two files from Zenodo (MD5-checked).

## Code information

| Path | Content |
|---|---|
| `run_all_experiments.py` | The complete pipeline (sections numbered in the file; see below) |
| `requirements.txt` | Python dependencies |
| `LICENSE`, `CITATION.cff` | Licence and citation information |

Sections of `run_all_experiments.py`:

| Section | Content |
|---|---|
| 0 | Paths, command-line options, output folder; an interrupted run continues where it stopped |
| 1 | Data: finding the volumes, slice extraction, data checks (267 slices, 10 patients, HU), near-duplicate check |
| 2 | Models: U-Net (7.77 M parameters), Attention U-Net (7.85 M), ResU-Net (8.12 M), ResUNet++ (4.09 M) |
| 3 | Metrics: Dice, soft Dice, IoU, accuracy, sensitivity, specificity, expected calibration error, Brier score |
| 4 | Training core: preprocessing (÷255 or lung window), augmentation, gradient accumulation, schedulers, best-epoch selection, early stopping, threshold tuning, data splits |
| 5 | Experiment runners: baseline, arms A–D, architecture benchmark, split sensitivity |
| 6 | Literal-batch-10 baseline |
| 7 | Held-out predictions for Figure 12 |
| 8 | Run scheduling: training stages, several GPUs in parallel, optional time budget |
| 9 | Statistics, tables and figures |
| 10 | Main program |

## Usage instructions

1. **Get the code and install the dependencies** (a CUDA-capable NVIDIA GPU is required):

   ```bash
   git clone https://github.com/AichaBenMakhlouf/Lung-ct-Segmentation-stability.git
   cd Lung-ct-Segmentation-stability
   pip install -r requirements.txt
   ```

   Install the PyTorch build that matches your CUDA version (https://pytorch.org).

2. **Get the data.** Download `COVID-19-CT-Seg_20cases.zip` and `Lung_Mask.zip` from
   https://doi.org/10.5281/zenodo.3757476 into a folder, for example `data/`. Either the zip files
   or their extracted folders work. If the files are missing, the script downloads them itself.

3. **Run everything:**

   ```bash
   python run_all_experiments.py --data-dir data --out outputs
   ```

   | Option | Meaning |
   |---|---|
   | `--data-dir` | Folder with the CT data (default `data`) |
   | `--out` | Output folder (default `outputs`) |
   | `--gpus N` | Number of GPUs; the default `0` uses all usable GPUs. Experiments are shared between GPUs, each experiment on one GPU. |
   | `--stages` | Subset of `faithful, tb10, gap, bench, splits, qual` (default: all) |
   | `--budget-hours H` | Stop starting new runs after about `H` hours (useful on time-limited machines) |
   | `--no-analysis` | Skip the statistics and figures |

   The script can be stopped and restarted at any time. Running the same command again continues
   where it stopped, because finished runs are saved immediately and skipped.

4. **Outputs** (in `--out`):
   - `results/`: one file per experiment with one row per training run.
     - `faithful_runs.csv`: accumulation baseline.
     - `faithful_truebatch10_all.csv` and `tb10_history_seed*.csv`: literal batch 10, with
       per-epoch curves.
     - `gap_decomposition.csv`: arms A–D.
     - `arch_benchmark.csv` and `pid_<arch>_seed<k>.csv`: architecture benchmark, with per-image Dice.
     - `leakage_probe.csv`: split sensitivity.
   - `tables/`: statistical summaries. `phase7_covid_report.txt` is the complete text report of all
     tests; there is also one CSV per analysis and `near_duplicates.csv`.
   - `figures_paper/`: Figures 4–13 of the article (PDF and PNG).
   - `results_bundle.zip`: all of the above, without CT data.
   - `data/` and `qualitative/`: the extracted slices and the Figure 12 predictions. These are CT
     data; do not redistribute them.

**Run time:** about 7 hours on two NVIDIA Tesla T4 GPUs. Mean time per training run of the
architecture benchmark (60 epochs maximum): U-Net 376 s, Attention U-Net 404 s, ResU-Net 396 s,
ResUNet++ 606 s.

## Requirements

- An NVIDIA GPU with CUDA. The study was run on two NVIDIA Tesla T4 GPUs (16 GB each).
- 64-bit Linux, Python 3.13.
- Python packages (see `requirements.txt`): PyTorch 2.11.0 (CUDA 13.0), NumPy 2.1.3, pandas 2.3.3,
  SciPy, scikit-learn, scikit-image, statsmodels, matplotlib, nibabel and tifffile.
- About 3 GB of disk space for the downloaded volumes and the extracted slices.

## Methodology

**Data processing.**
- From each `coronacases` volume, the lung-containing axial slices are found from the lung mask.
- An equal number of slices (26–27) is taken, evenly spaced over the lung extent. Each slice is
  rotated to anterior-up and padded to a square.
- The left and right lung labels are merged into one binary mask.
- Slices are resized to 256 × 256 with bilinear, anti-aliased interpolation.
- Inputs are either divided by 255 (baseline, as in the original ResUNet++ pipeline) or clipped to
  the lung window (centre −600 HU, width 1500 HU) and scaled to [0, 1].

**Training protocols.**
- *Baseline:* ResUNet++, Adam with learning rate 10⁻³, binary cross-entropy, 20 epochs,
  ReduceLROnPlateau, final-epoch weights, threshold 0.5.
- *Arms A–D:* cumulative changes, with the same 12 seeds (same split and initialization) in every
  arm.
- *Stabilized protocol:* lung-window input, BCE + Dice loss, augmentation, batch 8, cosine
  schedule, up to 60 epochs (40 in the split-sensitivity runs), early stopping (patience 15),
  best-epoch selection and a tuned threshold.

**Splits.**
- Random 80/20 slice-level split. When best-epoch selection, threshold tuning or early stopping is
  used, 20% of the training slices form an internal validation split; the held-out slices are never
  used for these choices.
- Z-blocked split: four position blocks per volume, one held out.
- Leave-one-patient-out: 10 folds.

**Statistics.**
- Bootstrap confidence intervals with 10,000 resamples.
- Wilcoxon signed-rank tests with Holm correction, and Levene's test for across-seed variability.
- Friedman test with Nemenyi post-hoc comparisons.
- Two one-sided tests (TOST) for equivalence, margin ±0.02 Dice.
- Wilson intervals for collapse proportions.
- A fractional-response GLM with cluster-robust standard errors for the residual-error analysis.
- A run counts as collapsed if its held-out Dice is below 0.80.

**Reproducibility.**
- Seeds are fixed: 0–7 (literal batch 10), 0–19 (accumulation baseline), 0–11 (arms A–D), 0–4
  (benchmark), 0–5 (random and Z-blocked splits).
- cuDNN auto-tuning is enabled, so GPU training is not bit-for-bit deterministic. Re-running gives
  slightly different values for individual runs.


## License and contribution guidelines

- **Code:** MIT License (see `LICENSE`).
- **Data:** the COVID-19-CT-Seg data is not part of this repository and keeps its own licence (CC BY
  4.0 for the Zenodo record; CC BY-NC-SA for the source scans and annotations).
