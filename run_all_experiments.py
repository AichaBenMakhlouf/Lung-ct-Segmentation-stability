"""
run_all_experiments.py -- complete pipeline of the study
"Training stability and architecture comparison in deep learning-based lung CT segmentation".

One command runs everything: slice extraction from the COVID-19-CT-Seg volumes, the near-duplicate
check, all 141 training runs (six experiments), the statistics, the tables and Figures 4-13.

    python run_all_experiments.py --data-dir /path/to/COVID-19-CT-Seg --out outputs

The networks, metrics, augmentation, training engine and experiment runners are the study code;
see README.md for the options, the outputs and the expected run time.
"""
from __future__ import annotations

import argparse
import os


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Lung CT segmentation stability study: all experiments, statistics and figures.")
    ap.add_argument("--data-dir", default="data",
                    help="folder with the COVID-19-CT-Seg data: the folders COVID-19-CT-Seg_20cases and "
                         "Lung_Mask, or the two Zenodo zip files (default: ./data). If the data is not "
                         "found, the two files are downloaded from Zenodo.")
    ap.add_argument("--out", default="outputs", help="output folder (default: ./outputs)")
    ap.add_argument("--gpus", type=int, default=0, help="number of GPUs to use; 0 = all usable GPUs")
    ap.add_argument("--stages", default="all",
                    help="comma-separated subset of: faithful, tb10, gap, bench, splits, qual (default: all)")
    ap.add_argument("--budget-hours", type=float, default=0.0,
                    help="0 = no limit (default). Otherwise no new training run starts unless it is expected "
                         "to finish within this many hours; run the same command again to continue.")
    ap.add_argument("--no-analysis", action="store_true", help="skip the statistics, tables and figures")
    args, _unknown = ap.parse_known_args(argv)          # tolerant when run inside a notebook
    return args


ARGS = _parse_args()
BUDGET_HOURS = ARGS.budget_hours if ARGS.budget_hours > 0 else 1e6
GPUS = ARGS.gpus
RUN_STAGES = ARGS.stages
RUN_ANALYSIS = not ARGS.no_analysis
os.environ.setdefault("LUNGCT_DATA_DIR", os.path.abspath(ARGS.data_dir))
os.environ.setdefault("LUNGCT_OUT", os.path.abspath(ARGS.out))

import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.transform import resize as sk_resize
from sklearn.model_selection import train_test_split

torch.backends.cudnn.benchmark = True          # as in the study code (not deterministic)
EPS = 1e-7
PRIOR_TABLE1 = dict(reported_dsc=0.9738, reported_acc=0.9599, reported_loss=0.0241)

# =============================================================================
# 0. PATHS, LOGGING, STATE
# =============================================================================
INPUT = Path(os.environ.get("LUNGCT_DATA_DIR", "data"))         # CT data supplied by the user
OUT = Path(os.environ.get("LUNGCT_OUT", "outputs"))
TMP = Path(os.environ.get("LUNGCT_TMP", str(OUT / "_scratch")))  # extracted / downloaded raw volumes
ROOT = str(OUT)                                                  # "root" argument of the runners
DATA = OUT / "data"
IMG_DIR, MSK_DIR = DATA / "2d_images", DATA / "2d_masks"
INDEX = DATA / "dataset_index.csv"
RESULTS, TABLES, LOGS = OUT / "results", OUT / "tables", OUT / "logs"
FIGS, FIGS_PAPER = OUT / "figures", OUT / "figures_paper"
QUAL_NPZ = OUT / "qualitative" / "corrected_unet.npz"
STATE = OUT / "lungct_state.json"
DEVICE = os.environ.get("LUNGCT_DEVICE", "cuda")

N_SLICES, N_PATIENTS = 267, 10
HU_WINDOW = (-600, 1500)                                         # centre, width (lung window)
ZENODO = {"COVID-19-CT-Seg_20cases.zip": "873617e1fdcbe92f8aa0ce83a4798a1f",
          "Lung_Mask.zip": "972b3d9b4c7b64d2c518b936bd98cb47"}
ZENODO_URL = "https://zenodo.org/records/3757476/files/{}?download=1"


def log(msg=""):
    print(msg, flush=True)


def banner(msg):
    log(f"\n{'=' * 78}\n{msg}   [{time.strftime('%Y-%m-%d %H:%M:%S')}]\n{'=' * 78}")


_START = time.time()


def session_start() -> float:
    """Start time of this run; the optional time budget is counted from here."""
    return _START


def read_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def write_state(**kw):
    st = read_state()
    st.update(kw)
    st["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if OUT.exists():
        st["progress"] = {k: list(stage_progress(k)) for k in STAGES}
        STATE.write_text(json.dumps(st, indent=2))


def ensure_dirs():
    for d in (DATA, RESULTS, TABLES, LOGS, FIGS, FIGS_PAPER, QUAL_NPZ.parent):
        d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 0b. OUTPUT FOLDER (new, or continued: finished runs are kept and skipped)
# =============================================================================
def setup_workspace():
    if STATE.exists():
        log(f"continuing in {OUT}: finished runs are kept and skipped")
    else:
        log(f"new output folder: {OUT}")
    ensure_dirs()
    write_state(created=read_state().get("created", time.strftime("%Y-%m-%d %H:%M:%S")))


def check_packages():
    need = {"nibabel": "nibabel", "tifffile": "tifffile", "skimage": "scikit-image",
            "sklearn": "scikit-learn", "scipy": "scipy", "statsmodels": "statsmodels",
            "matplotlib": "matplotlib"}
    import importlib
    missing = []
    for mod, pip in need.items():
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pip)
    if missing:
        log(f"installing {missing} ...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing])
        if r.returncode:
            log(f"!! could not install {missing}: install them with  pip install -r requirements.txt")
            return False
    log(f"packages OK  (torch {torch.__version__}, numpy {np.__version__}, pandas {pd.__version__})")
    return True


GPU_PROBE = r"""
import json, torch
out = []
for i in range(torch.cuda.device_count()):
    g = dict(i=i, name=torch.cuda.get_device_name(i), cap="%d%d" % torch.cuda.get_device_capability(i))
    try:
        x = torch.randn(2, 1, 32, 32, device=f"cuda:{i}")
        torch.nn.Conv2d(1, 2, 3).to(f"cuda:{i}")(x).sum().item(); g["ok"] = True
    except Exception as e:
        g["ok"] = False; g["err"] = str(e)[:200]
    out.append(g)
print(json.dumps(out))
"""


def check_gpus() -> int:
    """Usable GPUs, probed in a child process so this process never initialises CUDA
    (the training workers are forked from it)."""
    r = subprocess.run([sys.executable, "-c", GPU_PROBE], capture_output=True, text=True)
    try:
        gpus = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        gpus = []
    for g in gpus:
        log(f"  cuda:{g['i']} {g['name']} (sm_{g['cap']}) " + ("OK" if g["ok"] else "FAILED: " + g.get("err", "")))
    ok = sum(g["ok"] for g in gpus)
    if not ok:
        log("!! no usable CUDA GPU found")
    return ok


# =============================================================================
# 1. DATA: find the 10 'coronacases' volumes, convert them to the 267 2-D slices
# =============================================================================
def data_dir() -> Path:
    """Folder with the CT data (--data-dir)."""
    return INPUT


def _case_key(path) -> str:
    b = os.path.basename(str(path))
    for ext in (".nii.gz", ".nii"):
        if b.endswith(ext):
            b = b[: -len(ext)]
    return b.replace("_org_", "_")                    # some mirrors: coronacases_org_001 -> coronacases_001


def _kind(path) -> str | None:
    parts = [p.lower() for p in Path(path).parts[:-1]]
    name = os.path.basename(str(path)).lower()
    if any("infection" in p for p in parts):
        return None
    if any("lung_mask" in p or "lung mask" in p or "lungmask" in p for p in parts):
        return "mask"
    if any("20cases" in p or "ct_scan" in p or "ct-scan" in p for p in parts) or "_org_" in name:
        return "ct"
    return None


def find_volumes(roots) -> tuple[dict, dict]:
    ct, mk = {}, {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in sorted(root.glob("**/*.nii*")):
            if not p.name.startswith("coronacases"):
                continue
            k = _kind(p)
            if k == "ct":
                ct.setdefault(_case_key(p), str(p))
            elif k == "mask":
                mk.setdefault(_case_key(p), str(p))
    both = sorted(set(ct) & set(mk))
    return {c: ct[c] for c in both}, {c: mk[c] for c in both}


def _md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _extract(zpath: Path, out: Path, depth=0):
    """Extract a zip (and zips inside it, e.g. one upload holding both Zenodo zips)."""
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if not str((out / m).resolve()).startswith(str(out.resolve())):
                raise RuntimeError(f"unsafe path in {zpath}: {m}")
        z.extractall(out)
    if depth < 2:
        for inner in list(out.rglob("*.zip")):
            dest = inner.with_suffix("")
            if not dest.exists():
                _extract(inner, dest, depth + 1)
            inner.unlink()


def _zip_has_volumes(zpath) -> bool:
    try:
        with zipfile.ZipFile(zpath) as z:
            names = [os.path.basename(n).lower() for n in z.namelist()]
    except Exception:
        return False
    return any(n.startswith("coronacases") and ".nii" in n for n in names) or \
        any(n.endswith(".zip") and ("20cases" in n or "lung_mask" in n) for n in names)


def _list_inputs(limit=40) -> str:
    out = []
    for p in sorted(INPUT.glob("**/*")) if INPUT.exists() else []:
        if p.is_file() and len(p.relative_to(INPUT).parts) <= 4:
            out.append(f"    {p.relative_to(INPUT)}  ({p.stat().st_size / 1e6:.1f} MB)")
        if len(out) >= limit:
            break
    return "\n".join(out) or "    (empty)"


def _download(fname: str, dest: Path):
    url = ZENODO_URL.format(fname)
    for attempt in range(1, 4):
        try:
            log(f"  downloading {url} (attempt {attempt})")
            part = dest.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as fh:
                got, nxt = 0, 0
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    fh.write(b)
                    got += len(b)
                    if got >= nxt:
                        log(f"    {got / 1e6:8.0f} MB")
                        nxt += 200e6
            part.rename(dest)
            return
        except Exception as e:
            log(f"    failed: {e}")
            time.sleep(10 * attempt)
    raise SystemExit(f"download failed: {url}. Download COVID-19-CT-Seg_20cases.zip and Lung_Mask.zip from https://doi.org/10.5281/zenodo.3757476 and pass their folder with --data-dir.")


def locate_volumes() -> tuple[dict, dict]:
    src, scratch = data_dir(), TMP / "raw"
    log(f"looking for coronacases CT volumes + lung masks in {src}")
    ct, mk = find_volumes([src, scratch])
    if len(ct) < N_PATIENTS:
        for zp in sorted(src.glob("**/*.zip")) if src.exists() else []:
            if zp.name in ZENODO:
                log(f"  {zp.name}: MD5 {'OK' if _md5(zp) == ZENODO[zp.name] else 'differs from Zenodo'}")
            if not (scratch / zp.stem).exists() and _zip_has_volumes(zp):
                log(f"  extracting {zp.name} ...")
                _extract(zp, scratch / zp.stem)
        ct, mk = find_volumes([src, scratch])
    if len(ct) < N_PATIENTS:
        log(f"  only {len(ct)} CT/mask pairs found; contents of the data folder:\n{_list_inputs()}")
        for fname, md5 in ZENODO.items():
            if (scratch / fname[:-4]).exists():
                continue
            zp = scratch / fname
            scratch.mkdir(parents=True, exist_ok=True)
            _download(fname, zp)
            if _md5(zp) != md5:
                zp.unlink()
                raise SystemExit(f"MD5 mismatch for downloaded {fname}")
            _extract(zp, scratch / fname[:-4])
            zp.unlink()
        ct, mk = find_volumes([src, scratch])
    if len(ct) < N_PATIENTS:
        raise SystemExit(f"found {len(ct)} coronacases CT/mask pairs, need {N_PATIENTS}. CT volumes must be in a "
                         f"folder named like COVID-19-CT-Seg_20cases or ct_scans, masks in Lung_Mask or lung_mask.")
    log(f"  {len(ct)} CT/mask pairs found")
    return ct, mk


def _pad_square(a: np.ndarray, fill) -> np.ndarray:
    h, w = a.shape
    s = max(h, w)
    if h == w:
        return a
    out = np.full((s, s), fill, a.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = a
    return out


def convert_volumes(cts: dict, mks: dict, n_total=N_SLICES):
    """Port of convert_covid_ct_seg.py: equal slices per patient, evenly spaced over the lung
    extent, rotated anterior-up, padded square, left+right lung merged; per-slice covariates."""
    import nibabel as nib
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    MSK_DIR.mkdir(parents=True, exist_ok=True)
    cases = sorted(c for c in cts if c.startswith("coronacases"))
    base, extra = divmod(n_total, len(cases))
    per_case = {c: base + (i < extra) for i, c in enumerate(cases)}
    rows = []
    for pid, case in enumerate(cases):
        ci, mi = nib.load(cts[case]), nib.load(mks[case])
        ct = np.asarray(ci.dataobj, dtype=np.float32)
        mk = np.asarray(mi.dataobj) > 0
        assert ct.shape == mk.shape, f"{case}: CT {ct.shape} vs mask {mk.shape}"
        sx, sy, sz = (float(v) for v in ci.header.get_zooms()[:3])
        lung_k = np.where(mk.reshape(-1, mk.shape[2]).any(0))[0]
        k0, k1 = lung_k.min(), lung_k.max()
        air = float(ct.min())
        n_lung = len(lung_k)
        lung_k = lung_k[np.unique(np.round(np.linspace(0, n_lung - 1, per_case[case])).astype(int))]
        for k in lung_k:
            img = _pad_square(np.rot90(ct[:, :, k]), air)
            msk = _pad_square(np.rot90(mk[:, :, k]), False)
            name = f"{case}_Z_{k:04d}.tif"
            tifffile.imwrite(IMG_DIR / name, img.astype(np.float32))
            tifffile.imwrite(MSK_DIR / name, (msk * 255).astype(np.uint8))
            lung = img[msk]
            area = int(msk.sum())
            rows.append(dict(
                img_id=name, image_path=str(IMG_DIR / name), mask_path=str(MSK_DIR / name),
                z=int(k), z_norm=float((k - k0) / max(1, k1 - k0)), patient_id=case, patient_idx=pid,
                source="coronacases", pixel_mm=sx, slice_mm=sz,
                lung_area_px=area, lung_area_mm2=area * sx * sy, lung_volume_fraction=area / msk.size,
                lung_mean_hu=float(lung.mean()), lung_pd95_hu=float(np.percentile(lung, 95)),
                lung_pd05_hu=float(np.percentile(lung, 5)),
                img_min=float(ct[:, :, k].min()), img_max=float(ct[:, :, k].max())))
        log(f"  {case:20s} kept {len(lung_k):3d} of {n_lung:4d} lung slices  range [{ct.min():.0f}, {ct.max():.0f}]")
    df = pd.DataFrame(rows)
    df[["img_id", "lung_area_px", "lung_area_mm2", "lung_volume_fraction", "lung_mean_hu", "lung_pd95_hu",
        "lung_pd05_hu"]].to_csv(DATA / "lung_stats.csv", index=False)
    df.to_csv(INDEX, index=False)
    log(f"wrote {len(df)} slice/mask pairs from {df.patient_id.nunique()} patients -> {DATA}")


def data_ready() -> bool:
    try:
        df = pd.read_csv(INDEX)
    except Exception:
        return False
    return len(df) == N_SLICES and all((IMG_DIR / n).exists() and (MSK_DIR / n).exists() for n in df.img_id)


def fix_index_paths():
    df = pd.read_csv(INDEX)
    df["image_path"] = [str(IMG_DIR / n) for n in df.img_id]
    df["mask_path"] = [str(MSK_DIR / n) for n in df.img_id]
    df.to_csv(INDEX, index=False)


def validate_data():
    df = pd.read_csv(INDEX)
    bad = []
    if len(df) != N_SLICES:
        bad.append(f"{len(df)} slices instead of {N_SLICES}")
    if df.patient_id.nunique() != N_PATIENTS:
        bad.append(f"{df.patient_id.nunique()} patients instead of {N_PATIENTS}")
    if (df.img_min > -900).any():
        bad.append("not in Hounsfield units (slice minimum above -900)")
    if bad:
        raise SystemExit("data check failed: " + "; ".join(bad))
    log(f"data check OK: {len(df)} slices, {df.patient_id.nunique()} patients, HU [{df.img_min.min():.0f}, "
        f"{df.img_max.max():.0f}]")
    # information only: COVID consolidation makes some slices dense, so no limit is imposed here
    hu = df.lung_mean_hu
    log(f"  mean lung attenuation per slice: median {hu.median():.0f} HU, range [{hu.min():.0f}, {hu.max():.0f}] HU")
    per = df.groupby("patient_id").lung_mean_hu.agg(["median", "min", "max"]).round(0)
    log("  per patient (median / min / max HU):\n" + per.to_string())


def prepare_data():
    ensure_dirs()
    if data_ready():
        log("slices already prepared")
    else:
        ct, mk = locate_volumes()
        convert_volumes(ct, mk)
    fix_index_paths()
    validate_data()


def near_duplicate_check():
    """Paper Section 4: NCC between all pairs of lung-windowed slices resized to 128x128."""
    idx = pd.read_csv(INDEX).sort_values("img_id").reset_index(drop=True)
    X = np.stack([sk_resize(np.clip(tifffile.imread(IMG_DIR / n).astype(np.float32), -1350, 150),
                            (128, 128), preserve_range=True, anti_aliasing=True).ravel() for n in idx.img_id])
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    ncc = X @ X.T / X.shape[1]
    iu = np.triu_indices(len(X), 1)
    v = ncc[iu]
    same = idx.patient_id.values[iu[0]] == idx.patient_id.values[iu[1]]
    log(f"pairs with NCC > 0.98: {(v > 0.98).sum()}; max within a volume {v[same].max():.4f}; "
        f"max across volumes {v[~same].max():.4f}")
    rows = []
    for i, j in zip(*[a[v > 0.98] for a in iu]):
        a, b = idx.loc[i], idx.loc[j]
        if a.patient_id == b.patient_id:
            pos = idx[idx.patient_id == a.patient_id].sort_values("z").img_id.tolist()
            gap = abs(pos.index(a.img_id) - pos.index(b.img_id))
        else:
            gap = None                                   # pair from two different volumes
        rows.append(dict(a=a.img_id, b=b.img_id, ncc=ncc[i, j], selected_slice_gap=gap))
        if len(rows) <= 50:
            log(f"  {a.img_id} / {b.img_id}  NCC {ncc[i, j]:.4f}  selected-slice gap {gap}")
    pd.DataFrame(rows).to_csv(TABLES / "near_duplicates.csv", index=False)


_RAW_CACHE: dict = {}


def _load_raw(root: str, size: int):
    """All slices (sorted by img_id), raw HU and {0,1} mask, resized to size x size."""
    key = (root, size)
    if key in _RAW_CACHE:
        return _RAW_CACHE[key]
    df = pd.read_csv(Path(root) / "data" / "dataset_index.csv")
    df = df.loc[:, ~df.columns.duplicated()].sort_values("img_id").reset_index(drop=True)
    n = len(df)
    hu = np.empty((n, size, size), np.float32)
    mk = np.empty((n, size, size), np.float32)
    for i, name in enumerate(df.img_id):
        a = tifffile.imread(Path(root) / "data" / "2d_images" / name).astype(np.float32)
        b = tifffile.imread(Path(root) / "data" / "2d_masks" / name).astype(np.float32)
        hu[i] = sk_resize(a, (size, size), order=1, preserve_range=True, anti_aliasing=True)
        mk[i] = (sk_resize(b, (size, size), order=1, preserve_range=True,
                           anti_aliasing=True) > 127.5).astype(np.float32)
    _RAW_CACHE[key] = (df, hu, mk)
    return _RAW_CACHE[key]


# =============================================================================
# 2-5. PREPROCESSING, MODELS, METRICS, TRAINING ENGINE, EXPERIMENT RUNNERS
#      (the study code)
# =============================================================================
def _preprocess(hu: np.ndarray, mode: str, wc=-600, ww=1500) -> np.ndarray:
    if mode == "divide_255":                        # released defect (on int16 HU)
        return hu / 255.0
    if mode == "hu_window_minmax":                  # corrected
        lo, hi = wc - ww / 2, wc + ww / 2
        x = np.clip(hu, lo, hi)
        return (x - lo) / (hi - lo)
    raise ValueError(mode)


# ---- light augmentation (numpy, no extra deps) ------------------------------
def _augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, level: str):
    if level == "none":
        return x, y
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    if level in ("light", "full") and rng.random() < 0.5:
        x, y = x[::-1, :], y[::-1, :]
    if level == "full":
        k = int(rng.integers(0, 4))
        if k:
            x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:                       # gamma on the image only
            g = float(rng.uniform(0.8, 1.25))
            x = np.clip(x, 0, 1) ** g
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


class SliceDS(torch.utils.data.Dataset):
    def __init__(self, x, y, aug="none", seed=0):
        self.x, self.y, self.aug = x, y, aug
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        xi, yi = self.x[i], self.y[i]
        if self.aug != "none":
            xi, yi = _augment(xi, yi, self.rng, self.aug)
        return (torch.from_numpy(xi[None].copy()).float(),
                torch.from_numpy(yi[None].copy()).float())


# =============================================================================
# 2. MODELS
# =============================================================================
BN_EPS, BN_MOM = 1e-3, 0.01


def _bn(c):
    return nn.BatchNorm2d(c, eps=BN_EPS, momentum=BN_MOM)


# ---- 2a. faithful ResUNet++ (exact port of the released Keras model) --------
class _SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.f1 = nn.Linear(c, c // r, bias=False)
        self.f2 = nn.Linear(c // r, c, bias=False)

    def forward(self, x):
        s = F.relu(self.f1(x.mean((2, 3))))
        return x * torch.sigmoid(self.f2(s))[:, :, None, None]


class _Stem(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(ci, co, 3, padding=1), _bn(co)
        self.c2, self.sc = nn.Conv2d(co, co, 3, padding=1), nn.Conv2d(ci, co, 1)

    def forward(self, x):
        y = self.c2(F.relu(self.b1(self.c1(x))))
        return y + self.sc(x)


class _Res(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.se = _SE(ci)
        self.b1, self.c1 = _bn(ci), nn.Conv2d(ci, co, 3, stride=stride, padding=1)
        self.b2, self.c2 = _bn(co), nn.Conv2d(co, co, 3, padding=1)
        self.sc = nn.Conv2d(ci, co, 1, stride=stride)

    def forward(self, x):
        x = self.se(x)
        y = self.c1(F.relu(self.b1(x)))
        y = self.c2(F.relu(self.b2(y)))
        return y + self.sc(x)


class _ASPP(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.b = nn.ModuleList(
            nn.Sequential(nn.Conv2d(ci, co, 3, padding=d, dilation=d), _bn(co))
            for d in (6, 12, 18))
        self.b4 = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), _bn(co))
        self.proj = nn.Conv2d(co, co, 1)

    def forward(self, x):
        return self.proj(sum(b(x) for b in self.b) + self.b4(x))


class _Attn(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        f = c2
        self.b1, self.k1 = _bn(c1), nn.Conv2d(c1, f, 3, padding=1)
        self.b2, self.k2 = _bn(c2), nn.Conv2d(c2, f, 3, padding=1)
        self.b3, self.k3 = _bn(f), nn.Conv2d(f, f, 3, padding=1)

    def forward(self, x1, x2):
        a = F.max_pool2d(self.k1(F.relu(self.b1(x1))), 2)
        b = self.k2(F.relu(self.b2(x2)))
        return self.k3(F.relu(self.b3(a + b))) * x2


class ResUNetPP(nn.Module):
    """4,085,873 trainable params -- matches the released Keras summary."""
    def __init__(self, in_ch=1):
        super().__init__()
        self.c1 = _Stem(in_ch, 16)
        self.c2, self.c3, self.c4 = _Res(16, 32, 2), _Res(32, 64, 2), _Res(64, 128, 2)
        self.b1 = _ASPP(128, 256)
        self.a1, self.r1 = _Attn(64, 256), _Res(320, 128)
        self.a2, self.r2 = _Attn(32, 128), _Res(160, 64)
        self.a3, self.r3 = _Attn(16, 64), _Res(80, 32)
        self.ha, self.hc = _ASPP(32, 16), nn.Conv2d(16, 1, 1)

    def forward(self, x):
        c1 = self.c1(x); c2 = self.c2(c1); c3 = self.c3(c2); c4 = self.c4(c3)
        b1 = self.b1(c4)
        d = self.r1(torch.cat([F.interpolate(self.a1(c3, b1), scale_factor=2), c3], 1))
        d = self.r2(torch.cat([F.interpolate(self.a2(c2, d), scale_factor=2), c2], 1))
        d = self.r3(torch.cat([F.interpolate(self.a3(c1, d), scale_factor=2), c1], 1))
        return torch.sigmoid(self.hc(self.ha(d)))


# ---- 2b. baselines (comparable scale, standard designs) --------------------
def _cbr(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), _bn(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, padding=1), _bn(co), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, base=32):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3, self.e4 = _cbr(in_ch, b), _cbr(b, 2*b), _cbr(2*b, 4*b), _cbr(4*b, 8*b)
        self.pool = nn.MaxPool2d(2)
        self.bott = _cbr(8*b, 16*b)
        self.u4 = nn.ConvTranspose2d(16*b, 8*b, 2, 2); self.d4 = _cbr(16*b, 8*b)
        self.u3 = nn.ConvTranspose2d(8*b, 4*b, 2, 2);  self.d3 = _cbr(8*b, 4*b)
        self.u2 = nn.ConvTranspose2d(4*b, 2*b, 2, 2);  self.d2 = _cbr(4*b, 2*b)
        self.u1 = nn.ConvTranspose2d(2*b, b, 2, 2);    self.d1 = _cbr(2*b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3)); bn = self.bott(self.pool(e4))
        d = self.d4(torch.cat([self.u4(bn), e4], 1))
        d = self.d3(torch.cat([self.u3(d), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return torch.sigmoid(self.out(d))


class _AttnGate(nn.Module):
    def __init__(self, cg, cx, ci):
        super().__init__()
        self.wg = nn.Conv2d(cg, ci, 1); self.wx = nn.Conv2d(cx, ci, 1)
        self.psi = nn.Conv2d(ci, 1, 1)

    def forward(self, g, x):
        a = torch.sigmoid(self.psi(F.relu(self.wg(g) + self.wx(x))))
        return x * a


class AttUNet(nn.Module):
    def __init__(self, in_ch=1, base=32):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3, self.e4 = _cbr(in_ch, b), _cbr(b, 2*b), _cbr(2*b, 4*b), _cbr(4*b, 8*b)
        self.pool = nn.MaxPool2d(2); self.bott = _cbr(8*b, 16*b)
        self.u4 = nn.ConvTranspose2d(16*b, 8*b, 2, 2); self.g4 = _AttnGate(8*b, 8*b, 4*b); self.d4 = _cbr(16*b, 8*b)
        self.u3 = nn.ConvTranspose2d(8*b, 4*b, 2, 2);  self.g3 = _AttnGate(4*b, 4*b, 2*b); self.d3 = _cbr(8*b, 4*b)
        self.u2 = nn.ConvTranspose2d(4*b, 2*b, 2, 2);  self.g2 = _AttnGate(2*b, 2*b, b);   self.d2 = _cbr(4*b, 2*b)
        self.u1 = nn.ConvTranspose2d(2*b, b, 2, 2);    self.g1 = _AttnGate(b, b, b // 2);  self.d1 = _cbr(2*b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3)); bn = self.bott(self.pool(e4))
        u = self.u4(bn); d = self.d4(torch.cat([u, self.g4(u, e4)], 1))
        u = self.u3(d);  d = self.d3(torch.cat([u, self.g3(u, e3)], 1))
        u = self.u2(d);  d = self.d2(torch.cat([u, self.g2(u, e2)], 1))
        u = self.u1(d);  d = self.d1(torch.cat([u, self.g1(u, e1)], 1))
        return torch.sigmoid(self.out(d))


class _ResCBR(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.body = _cbr(ci, co)
        self.sc = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        return F.relu(self.body(x) + self.sc(x))


class ResUNet(nn.Module):
    def __init__(self, in_ch=1, base=32):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3, self.e4 = _ResCBR(in_ch, b), _ResCBR(b, 2*b), _ResCBR(2*b, 4*b), _ResCBR(4*b, 8*b)
        self.pool = nn.MaxPool2d(2); self.bott = _ResCBR(8*b, 16*b)
        self.u4 = nn.ConvTranspose2d(16*b, 8*b, 2, 2); self.d4 = _ResCBR(16*b, 8*b)
        self.u3 = nn.ConvTranspose2d(8*b, 4*b, 2, 2);  self.d3 = _ResCBR(8*b, 4*b)
        self.u2 = nn.ConvTranspose2d(4*b, 2*b, 2, 2);  self.d2 = _ResCBR(4*b, 2*b)
        self.u1 = nn.ConvTranspose2d(2*b, b, 2, 2);    self.d1 = _ResCBR(2*b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3)); bn = self.bott(self.pool(e4))
        d = self.d4(torch.cat([self.u4(bn), e4], 1))
        d = self.d3(torch.cat([self.u3(d), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return torch.sigmoid(self.out(d))


ARCHS = {"unet": UNet, "attn_unet": AttUNet, "resunet": ResUNet, "resunetpp": ResUNetPP}


def build(name: str) -> nn.Module:
    return ARCHS[name]()


# =============================================================================
# 3. METRICS
# =============================================================================
def soft_dice(p, t):
    p, t = p.reshape(-1), t.reshape(-1)
    return ((2 * (p * t).sum() + EPS) / (p.sum() + t.sum() + EPS)).item()


def hard_stats(p, t, thr=0.5):
    p = (p > thr).float().reshape(-1); t = (t > 0.5).float().reshape(-1)
    i = (p * t).sum()
    return dict(dice=((2 * i + EPS) / (p.sum() + t.sum() + EPS)).item(),
                iou=((i + EPS) / ((p + t - p * t).sum() + EPS)).item(),
                acc=(p == t).float().mean().item(),
                sens=((i + EPS) / (t.sum() + EPS)).item(),
                spec=(((1 - p) * (1 - t)).sum() + EPS) / ((1 - t).sum() + EPS))


def per_image_dice(pred, tgt, thr=0.5):
    p = (pred > thr).float(); t = (tgt > 0.5).float()
    d = []
    for k in range(len(p)):
        pk, tk = p[k].reshape(-1), t[k].reshape(-1)
        i = (pk * tk).sum()
        d.append(((2 * i + EPS) / (pk.sum() + tk.sum() + EPS)).item())
    return np.array(d)


def ece_brier(pred, tgt, bins=15):
    p = pred.reshape(-1).cpu().numpy(); t = (tgt.reshape(-1) > 0.5).cpu().numpy().astype(float)
    brier = float(np.mean((p - t) ** 2))
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            ece += m.mean() * abs(t[m].mean() - p[m].mean())
    return float(ece), brier


# =============================================================================
# 4. TRAIN / EVAL CORE
# =============================================================================
@dataclass
class Cfg:
    arm: str = "faithful"          # faithful | corrected
    arch: str = "resunetpp"
    size: int = 256
    norm: str = "divide_255"       # divide_255 | hu_window_minmax
    aug: str = "none"              # none | light | full
    loss: str = "bce"             # bce | bce_dice
    epochs: int = 20
    batch: int = 10
    lr: float = 1e-3
    sched: str = "plateau"        # plateau | cosine
    early_stop: int = 0           # 0 = off (faithful)
    select: str = "last"          # last | best_val
    thr: str = "fixed"           # fixed(0.5) | tuned
    split: str = "random_slice"   # random_slice | z_blocked | patient_lopo
    z_K: int = 4


def _split_indices(df, cfg: Cfg, seed):
    n = len(df)
    if cfg.split == "random_slice":
        tr, va = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
        return tr, va
    if cfg.split == "patient_lopo":
        # leave-one-patient-out: seed s holds out the s-th patient (protocol §Sensitivity:
        # replaces the Z-blocked approximation when true patient labels exist).
        pats = sorted(df["patient_id"].unique())
        held = pats[seed % len(pats)]
        va = np.flatnonzero(df["patient_id"].to_numpy() == held)
        tr = np.setdiff1d(np.arange(n), va)
        return tr, va
    # multi-volume data: raw slice index is not comparable across patients, so band
    # on the within-patient lung position when available.
    zcol = "z_norm" if "z_norm" in df.columns else "z"
    order = df.sort_values(zcol).index.to_numpy()
    bands = np.array_split(order, cfg.z_K)
    rng = np.random.default_rng(seed)
    held = bands[rng.integers(0, cfg.z_K)]
    va = np.sort(held)
    tr = np.setdiff1d(np.arange(n), va)
    return tr, va


def _loss_fn(kind):
    bce = nn.BCELoss()
    if kind == "bce":
        return lambda o, y: bce(o, y)
    def _bd(o, y):
        d = 1 - (2 * (o * y).sum() + 1) / (o.sum() + y.sum() + 1)
        return bce(o, y) + d
    return _bd


def _safe_micro_batch(size: int) -> int:
    """VRAM-safe micro-batch on a 2GB card (profiled 2026-09-04: bs=10@256px thrashes
    VRAM and drops throughput ~100x; bs<=4@256px and bs<=8@128px are fast and stay well
    under the cliff). True batch semantics for larger cfg.batch are restored via
    gradient accumulation in train_one, so this only trades a bit of BatchNorm-statistics
    fidelity (computed per micro-batch) for the ability to run at all on this GPU."""
    if size <= 128:
        return 8
    if size <= 256:
        return 4
    return 2


@torch.no_grad()
def _infer(model, x, device, bs=None):
    model.eval()
    bs = bs or _safe_micro_batch(x.shape[-1]) * 2
    out = [model(torch.from_numpy(x[i:i+bs][:, None]).float().to(device)).cpu()
           for i in range(0, len(x), bs)]
    return torch.cat(out)


def _train_one_core(root, cfg: Cfg, seed, device="cuda", verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    df, hu, mk = _load_raw(root, cfg.size)
    X = _preprocess(hu, cfg.norm)
    tr, va = _split_indices(df, cfg, seed)

    inner_tr, inner_va = (tr, None)
    if cfg.select == "best_val" or cfg.thr == "tuned" or cfg.early_stop:
        inner_tr, inner_va = train_test_split(tr, test_size=0.2, random_state=seed)

    micro = min(cfg.batch, _safe_micro_batch(cfg.size)) if device == "cuda" else cfg.batch
    accum = max(1, -(-cfg.batch // micro))     # ceil(cfg.batch / micro); emulates true batch size
    ds = SliceDS(X[inner_tr], mk[inner_tr], aug=cfg.aug, seed=seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=micro, shuffle=True, drop_last=False)

    model = build(cfg.arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if cfg.sched == "plateau":
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.2, patience=10, min_lr=1e-5)
    else:
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    lossf = _loss_fn(cfg.loss)

    best_state, best_metric, bad = None, -1, 0
    monX = X[inner_va] if inner_va is not None else X[va]
    monY = mk[inner_va] if inner_va is not None else mk[va]
    hist = []
    for ep in range(cfg.epochs):
        model.train()
        tl = n = 0.0
        opt.zero_grad()
        for i, (xb, yb) in enumerate(dl):
            xb, yb = xb.to(device), yb.to(device)
            o = model(xb); l = lossf(o, yb)
            (l / accum).backward()
            if (i + 1) % accum == 0:
                opt.step(); opt.zero_grad()
            tl += l.item(); n += 1
        if n % accum != 0:
            opt.step(); opt.zero_grad()
        pv = _infer(model, monX, device)
        vloss = nn.functional.binary_cross_entropy(pv, torch.from_numpy(monY[:, None]).float()).item()
        vdice = soft_dice(pv, torch.from_numpy(monY[:, None]).float())
        if cfg.sched == "plateau":
            sch.step(vloss)
        else:
            sch.step()
        hist.append(dict(epoch=ep+1, train_loss=tl/n, mon_loss=vloss, mon_soft_dice=vdice,
                         lr=opt.param_groups[0]["lr"]))
        if verbose:
            print(f"    ep{ep+1:02d} tl {tl/n:.4f}  mon_loss {vloss:.4f}  mon_dice {vdice:.4f}")
        score = vdice
        if score > best_metric:
            best_metric, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if cfg.early_stop and bad >= cfg.early_stop:
                break

    if cfg.select == "best_val" and best_state is not None:
        model.load_state_dict(best_state)

    # threshold
    thr = 0.5
    if cfg.thr == "tuned" and inner_va is not None:
        pv = _infer(model, X[inner_va], device)
        tv = torch.from_numpy(mk[inner_va][:, None]).float()
        thr = max(np.arange(0.05, 0.96, 0.05),
                  key=lambda t: soft_dice((pv > t).float(), tv))

    # held-out evaluation
    pt = _infer(model, X[va], device)
    tt = torch.from_numpy(mk[va][:, None]).float()
    hs = hard_stats(pt, tt, thr=thr)
    pid = per_image_dice(pt, tt, thr=thr)
    ece, brier = ece_brier(pt, tt)
    last = hist[-1]

    row = dict(
        **{k: v for k, v in asdict(cfg).items()},
        seed=seed, n_train=len(tr), n_val=len(va), epochs_run=len(hist),
        thr_used=float(thr),
        # what the prior Table 1 actually shows == final-epoch TRAIN row:
        reportedlike_train_loss=last["train_loss"],
        # true held-out:
        heldout_soft_dice=soft_dice(pt, tt),
        heldout_dice=hs["dice"], heldout_iou=hs["iou"], heldout_acc=hs["acc"],
        heldout_sens=hs["sens"], heldout_spec=float(hs["spec"]),
        heldout_dice_median=float(np.median(pid)),
        heldout_dice_iqr=float(np.percentile(pid, 75) - np.percentile(pid, 25)),
        heldout_frac_empty_pred=float(np.mean(pid == 0)),
        heldout_ece=ece, heldout_brier=brier,
        best_mon_soft_dice=best_metric,
    )
    val_ids = df.iloc[np.asarray(va)]["img_id"].tolist()
    pid_df = pd.DataFrame(dict(img_id=val_ids, dice=pid))
    return row, hist, pid_df



# =============================================================================
# 5. EXPERIMENT RUNNERS
# =============================================================================
def _append_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def _already_done(path, key_cols: dict) -> bool:
    """True if a row matching every key_cols item already exists in <path> (resume support)."""
    if not os.path.exists(path):
        return False
    try:
        df = pd.read_csv(path)
    except Exception:
        return False
    m = pd.Series(True, index=df.index)
    for k, v in key_cols.items():
        if k not in df.columns:
            return False
        m &= (df[k].astype(str) == str(v))
    return bool(m.any())


def run_faithful(out_dir, n_seeds=20, device="cuda", resume=True):
    """O1 -- exact released recipe, n_seeds repetitions (unseeded split emulated by seed sweep)."""
    root = out_dir
    csv = os.path.join(out_dir, "results", "faithful_runs.csv")
    rows, hists = [], {}
    for s in range(n_seeds):
        if resume and _already_done(csv, dict(experiment="faithful", seed=s)):
            print(f"[faithful seed {s}] already done -- skip"); continue
        t0 = time.time()
        cfg = Cfg(arm="faithful", arch="resunetpp", size=256, norm="divide_255",
                  aug="none", loss="bce", epochs=20, batch=10, lr=1e-3,
                  sched="plateau", early_stop=0, select="last", thr="fixed",
                  split="random_slice")
        row, hist, _ = train_one(root, cfg, seed=s, device=device, verbose=(s == 0))
        row["experiment"] = "faithful"
        row["secs"] = round(time.time() - t0)
        _append_csv(csv, [row])
        rows.append(row); hists[s] = hist
        print(f"[faithful seed {s}] heldout Dice@thr {row['heldout_dice']:.4f} "
              f"soft {row['heldout_soft_dice']:.4f} acc {row['heldout_acc']:.4f} "
              f"empty-pred {row['heldout_frac_empty_pred']:.2f}  ({row['secs']}s)")
    hp = os.path.join(out_dir, "results", "faithful_histories.json")
    if hists:
        old = json.load(open(hp)) if os.path.exists(hp) else {}
        old.update({str(k): v for k, v in hists.items()})
        json.dump(old, open(hp, "w"))
    p = csv
    d = pd.read_csv(csv)
    d = d[d.experiment == "faithful"]
    print("\n=== O1 SUMMARY (n_seeds={}) ===".format(n_seeds))
    print(f"prior Table 1 (labelled 'validation'): DSC {PRIOR_TABLE1['reported_dsc']}  "
          f"acc {PRIOR_TABLE1['reported_acc']}")
    print(f"reproduced true held-out Dice@0.5 : {d.heldout_dice.mean():.4f} +/- {d.heldout_dice.std():.4f}"
          f"  [{d.heldout_dice.min():.4f}, {d.heldout_dice.max():.4f}]")
    print(f"reproduced held-out soft-Dice     : {d.heldout_soft_dice.mean():.4f} +/- {d.heldout_soft_dice.std():.4f}")
    print(f"reproduced held-out accuracy      : {d.heldout_acc.mean():.4f} +/- {d.heldout_acc.std():.4f}")
    print(f"runs predicting ~empty mask       : {(d.heldout_frac_empty_pred>0.5).mean()*100:.0f}%")
    print("wrote", p)
    return p


def run_gap_decomposition(out_dir, n_seeds=20, device="cuda"):
    """O2 -- switch on one correction at a time; attribute the Dice change to each."""
    arms = [
        ("A_faithful",        Cfg(arm="faithful", norm="divide_255", aug="none",
                                  select="last", thr="fixed", epochs=20, sched="plateau")),
        ("B_heldout_thresh",  Cfg(arm="faithful", norm="divide_255", aug="none",
                                  select="best_val", thr="tuned", epochs=20, sched="plateau")),
        ("C_hu_window",       Cfg(arm="corrected", norm="hu_window_minmax", aug="none",
                                  select="best_val", thr="tuned", epochs=20, sched="plateau")),
        ("D_augmentation",    Cfg(arm="corrected", norm="hu_window_minmax", aug="full",
                                  select="best_val", thr="tuned", epochs=40, sched="cosine",
                                  early_stop=15)),
    ]
    csv = os.path.join(out_dir, "results", "gap_decomposition.csv")
    for name, cfg in arms:
        for s in range(n_seeds):
            if _already_done(csv, dict(experiment="gap_decomposition", arm_name=name, seed=s)):
                print(f"[{name} seed {s}] skip"); continue
            t0 = time.time()
            row, _, _ = train_one(out_dir, cfg, seed=s, device=device)
            row.update(experiment="gap_decomposition", arm_name=name, secs=round(time.time()-t0))
            _append_csv(csv, [row])
            print(f"[{name} seed {s}] heldout Dice {row['heldout_dice']:.4f}  ({row['secs']}s)")
    p = csv
    d = pd.read_csv(csv)
    d = d[d.experiment == "gap_decomposition"].groupby("arm_name").heldout_dice.agg(["mean", "std"])
    print("\n=== O2 gap decomposition (held-out Dice@thr) ===")
    print(d)
    print("wrote", p)
    return p


def run_arch_benchmark(out_dir, n_seeds=5, device="cuda", archs=tuple(ARCHS)):
    """O3/O4 -- corrected protocol, all architectures, matched budget."""
    csv = os.path.join(out_dir, "results", "arch_benchmark.csv")
    for arch in archs:
        for s in range(n_seeds):
            if _already_done(csv, dict(experiment="arch_benchmark", arch=arch, seed=s)):
                print(f"[{arch} seed {s}] skip"); continue
            t0 = time.time()
            cfg = Cfg(arm="corrected", arch=arch, norm="hu_window_minmax", aug="full",
                      loss="bce_dice", epochs=60, batch=8, sched="cosine", early_stop=15,
                      select="best_val", thr="tuned", split="random_slice")
            row, _, pid_df = train_one(out_dir, cfg, seed=s, device=device)
            row.update(experiment="arch_benchmark", secs=round(time.time()-t0))
            _append_csv(csv, [row])
            pid_df.assign(arch=arch, seed=s).to_csv(
                os.path.join(out_dir, "results", f"pid_{arch}_seed{s}.csv"), index=False)
            print(f"[{arch} seed {s}] heldout Dice {row['heldout_dice']:.4f} "
                  f"IoU {row['heldout_iou']:.4f} ECE {row['heldout_ece']:.3f}  ({row['secs']}s)")
    p = csv
    print(pd.read_csv(csv).query("experiment=='arch_benchmark'").groupby("arch").heldout_dice.agg(["mean", "std"]))
    print("wrote", p)
    return p


def run_leakage_probe(out_dir, n_seeds=20, Ks=(4, 8), device="cuda",
                      archs=tuple(ARCHS), schemes=("random_slice", "z_blocked"),
                      n_lopo=None):
    """O6 -- random-slice vs Z-blocked split, same models. Approximate leakage bound.
    schemes may include "patient_lopo" (needs a patient_id column); it runs one fold per
    patient (n_lopo folds, default = number of patients) instead of n_seeds."""
    csv = os.path.join(out_dir, "results", "leakage_probe.csv")
    for arch in archs:
        for scheme in schemes:
            K_list = list(Ks) if scheme == "z_blocked" else [0]
            if scheme == "patient_lopo":
                df_idx = pd.read_csv(os.path.join(out_dir, "data", "dataset_index.csv"))
                seeds = range(n_lopo or df_idx["patient_id"].nunique())
            else:
                seeds = range(n_seeds)
            for K in K_list:
                for s in seeds:
                    if _already_done(csv, dict(experiment="leakage_probe", arch=arch,
                                               scheme=scheme, z_K=K, seed=s)):
                        continue
                    t0 = time.time()
                    cfg = Cfg(arm="corrected", arch=arch, norm="hu_window_minmax",
                              aug="full", loss="bce_dice", epochs=40, batch=8,
                              sched="cosine", early_stop=15, select="best_val",
                              thr="tuned", split=scheme, z_K=(K or 4))
                    row, _, _ = train_one(out_dir, cfg, seed=s, device=device)
                    row.update(experiment="leakage_probe", scheme=scheme, z_K=K,
                               secs=round(time.time()-t0))
                    _append_csv(csv, [row])
            print(f"[{arch} {scheme}] done")
    p = csv
    d = pd.read_csv(csv).query("experiment=='leakage_probe'").groupby(
        ["arch", "scheme"]).heldout_dice.mean().unstack()
    print("\n=== O6 leakage probe (mean held-out Dice) ===")
    print(d)
    print("wrote", p)
    return p


# =============================================================================
# 6. LITERAL BATCH 10 BASELINE
# =============================================================================
def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


_TB_CACHE: dict = {}


def _tb10_split(seed, size=256, val_fraction=0.20):
    """Released data pipeline: resize (bilinear), x/255 and y/255, unseeded-style random split."""
    if "stack" not in _TB_CACHE:
        idx = pd.read_csv(INDEX).sort_values("img_id").reset_index(drop=True)
        n = len(idx)
        x = np.empty((n, size, size, 1), np.float32)
        y = np.empty((n, size, size, 1), np.float32)
        for i, name in enumerate(idx.img_id):
            im = tifffile.imread(IMG_DIR / name).astype(np.float32)
            mk = tifffile.imread(MSK_DIR / name).astype(np.float32)
            x[i] = sk_resize(im, (size, size, 1), order=1, preserve_range=True)
            y[i] = sk_resize(mk, (size, size, 1), order=1, preserve_range=True)
        x /= 255.0
        y /= 255.0
        _TB_CACHE["stack"] = (x, y, idx["img_id"].tolist())
    x, y, ids = _TB_CACHE["stack"]
    xtr, xva, ytr, yva, itr, iva = train_test_split(x, y, ids, test_size=val_fraction, random_state=seed)
    chw = lambda a: np.transpose(a, (0, 3, 1, 2)).copy()
    return chw(xtr), chw(ytr), chw(xva), chw(yva)


def _tb10_hard(pred, tgt, thr=0.5):
    p = (pred > thr).float().reshape(-1); t = (tgt > 0.5).float().reshape(-1)
    inter = (p * t).sum()
    dice = (2 * inter + EPS) / (p.sum() + t.sum() + EPS)
    iou = (inter + EPS) / ((p + t - p * t).sum() + EPS)
    acc = (p == t).float().mean()
    return dict(dice=dice.item(), iou=iou.item(), acc=acc.item())


@torch.no_grad()
def _tb10_eval(model, x, y, device, bs=16):
    model.eval()
    preds = [model(torch.from_numpy(x[i:i + bs]).to(device)).cpu() for i in range(0, len(x), bs)]
    pred = torch.cat(preds); tgt = torch.from_numpy(y)
    return pred, tgt, nn.functional.binary_cross_entropy(pred, tgt).item()


def run_tb10_seed(seed, epochs=20, lr=1e-3, bs=10):
    """ResUNet++, BCE, Adam 1e-3, true batch 10, 20 epochs, ReduceLROnPlateau(val loss), last epoch."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    xtr, ytr, xva, yva = _tb10_split(seed)
    model = ResUNetPP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.2, patience=10, min_lr=1e-5)
    lossf = nn.BCELoss()
    hist = []
    idx = np.arange(len(xtr))
    for ep in range(epochs):
        model.train()
        np.random.shuffle(idx)
        tr_loss = tr_dice = nb = 0.0
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            xb = torch.from_numpy(xtr[j]).to(device)
            yb = torch.from_numpy(ytr[j]).to(device)
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item(); tr_dice += soft_dice(out.detach(), yb); nb += 1
        tr_loss /= nb; tr_dice /= nb
        pred, tgt, va_loss = _tb10_eval(model, xva, yva, device)
        va_soft = soft_dice(pred, tgt)
        va_hard = _tb10_hard(pred, tgt)
        sched.step(va_loss)
        lr_now = opt.param_groups[0]["lr"]
        hist.append(dict(epoch=ep + 1, lr=lr_now, train_loss=tr_loss, train_soft_dice=tr_dice,
                         val_loss=va_loss, val_soft_dice=va_soft, val_dice_thr=va_hard["dice"],
                         val_iou_thr=va_hard["iou"], val_acc_thr=va_hard["acc"]))
        log(f"  tb10 seed {seed} ep {ep + 1:2d}/{epochs}  train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} "
            f"val_softDice {va_soft:.4f} val_Dice@0.5 {va_hard['dice']:.4f}  lr {lr_now:.0e}")
    pd.DataFrame(hist).to_csv(RESULTS / f"tb10_history_seed{seed}.csv", index=False)
    last = hist[-1]
    row = dict(seed=seed, n_train=len(xtr), n_val=len(xva),
               reported_like_train_softDice=last["train_soft_dice"], reported_like_train_loss=last["train_loss"],
               heldout_softDice=last["val_soft_dice"], heldout_Dice_thr0p5=last["val_dice_thr"],
               heldout_IoU_thr0p5=last["val_iou_thr"], heldout_acc_thr0p5=last["val_acc_thr"],
               heldout_loss=last["val_loss"], best_heldout_softDice=max(h["val_soft_dice"] for h in hist),
               best_heldout_Dice_thr=max(h["val_dice_thr"] for h in hist))
    out = RESULTS / "faithful_truebatch10_all.csv"
    prev = pd.read_csv(out) if out.exists() else pd.DataFrame()
    pd.concat([prev, pd.DataFrame([row])], ignore_index=True) \
      .drop_duplicates(subset="seed", keep="last").to_csv(out, index=False)
    log(f"[tb10 seed {seed}] held-out Dice@0.5 final {row['heldout_Dice_thr0p5']:.4f}  best {row['best_heldout_Dice_thr']:.4f}")
    return row


# =============================================================================
# 7. FIGURE 12 INPUTS (held-out predictions of one U-Net)
# =============================================================================
def make_qualitative(device=None):
    """One corrected-protocol U-Net (benchmark settings, seed 0); keep its held-out predictions."""
    device = device or DEVICE
    calls, g = [], globals()
    orig = g["_infer"]

    def _capture(model, x, device, bs=None):
        out = orig(model, x, device, bs)
        calls.append(out.numpy()[:, 0])
        return out

    cfg = Cfg(arm="corrected", arch="unet", norm="hu_window_minmax", aug="full", loss="bce_dice",
              epochs=60, batch=8, sched="cosine", early_stop=15, select="best_val", thr="tuned",
              split="random_slice")
    g["_infer"] = _capture
    try:
        row, _, pid = _train_one_core(ROOT, cfg, seed=0, device=device)
    finally:
        g["_infer"] = orig
    df, hu, mk = _load_raw(ROOT, cfg.size)
    _, va = _split_indices(df, cfg, 0)
    pred = calls[-1]
    assert len(pred) == len(va)
    QUAL_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(QUAL_NPZ, ids=df.iloc[va]["img_id"].to_numpy(), img=hu[va], gt=mk[va], pred=pred,
                        thr=row["thr_used"], dice=pid["dice"].to_numpy())
    log(f"[qual] held-out Dice {row['heldout_dice']:.4f}, thr {row['thr_used']:.2f}, {len(va)} slices -> {QUAL_NPZ}")


# =============================================================================
# 8. TIME BUDGET + STAGES
# =============================================================================
ARCH_FACTOR = {"unet": 1.0, "attn_unet": 1.1, "resunet": 1.2, "resunetpp": 2.0, "tb10": 2.0}
DEFAULT_SPE = {"unet": 10.0, "attn_unet": 11.0, "resunet": 12.0, "resunetpp": 20.0, "tb10": 20.0}


class BudgetExhausted(Exception):
    pass


def _timing_file() -> Path:
    return LOGS / f"timing_{os.environ.get('LUNGCT_TAG', 'main')}.json"


def load_timing() -> dict:
    spe = {}
    for f in glob.glob(str(LOGS / "timing_*.json")):
        try:
            for k, v in json.load(open(f)).items():
                spe[k] = max(spe.get(k, 0.0), float(v))
        except Exception:
            pass
    return spe


def _deadline() -> float:
    return session_start() + float(os.environ.get("LUNGCT_BUDGET_HOURS", "1e6")) * 3600


def budget_check(what: str, key: str, epochs: int):
    """Raise BudgetExhausted if a run of `epochs` epochs would not finish before the deadline."""
    spe = load_timing()
    s = spe.get(key)
    if s is None:
        known = [v / ARCH_FACTOR[k] for k, v in spe.items() if k in ARCH_FACTOR]
        s = max(known) * ARCH_FACTOR.get(key, 2.0) if known else DEFAULT_SPE.get(key, 20.0)
    need, left = s * epochs * 1.15 + 30, _deadline() - time.time()
    if need > left:
        raise BudgetExhausted(f"{what}: needs ~{need / 60:.0f} min, {left / 60:.0f} min left")


def record_timing(key: str, secs: float, epochs_run: int):
    LOGS.mkdir(parents=True, exist_ok=True)
    f = _timing_file()
    try:
        d = json.loads(f.read_text())
    except Exception:
        d = {}
    v = secs / max(1, epochs_run)
    d[key] = max(d.get(key, 0.0), v)
    f.write_text(json.dumps(d, indent=1))


def train_one(root, cfg, seed, device="cuda", verbose=False):
    """Budget-guarded train_one: the runners above call this name."""
    budget_check(f"{cfg.arch} {cfg.split} seed {seed}", cfg.arch, cfg.epochs)
    t0 = time.time()
    out = _train_one_core(root, cfg, seed, device=device, verbose=verbose)
    record_timing(cfg.arch, time.time() - t0, int(out[0].get("epochs_run", cfg.epochs)))
    return out


STAGES = {
    "faithful": dict(total=20, unit=40, desc="baseline, gradient accumulation (ResUNet++, 20 seeds)"),
    "tb10":     dict(total=8,  unit=45, desc="baseline, literal batch 10 (ResUNet++, 8 seeds)"),
    "gap":      dict(total=48, unit=50, desc="progressive protocol, arms A-D x 12 seeds"),
    "bench":    dict(total=20, unit=80, desc="architecture benchmark, 4 architectures x 5 seeds"),
    "splits":   dict(total=44, unit=60, desc="split sensitivity, U-Net + ResUNet++ (6 + 6 seeds, 10 LOPO folds)"),
    "qual":     dict(total=1,  unit=60, desc="U-Net predictions for Figure 12"),
}


def _csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def stage_progress(name) -> tuple[int, int]:
    total = STAGES[name]["total"]
    if name == "faithful":
        d = _csv(RESULTS / "faithful_runs.csv")
        done = 0 if d is None else d[(d.experiment == "faithful") & (d.seed < 20)].seed.nunique()
    elif name == "tb10":
        d = _csv(RESULTS / "faithful_truebatch10_all.csv")
        done = 0 if d is None else sum(1 for s in set(d.seed)
                                        if s < 8 and (RESULTS / f"tb10_history_seed{s}.csv").exists())
    elif name == "gap":
        d = _csv(RESULTS / "gap_decomposition.csv")
        done = 0 if d is None else len(d[d.seed < 12].drop_duplicates(["arm_name", "seed"]))
    elif name == "bench":
        d = _csv(RESULTS / "arch_benchmark.csv")
        done = 0 if d is None else len(d[d.seed < 5].drop_duplicates(["arch", "seed"]))
    elif name == "splits":
        d = _csv(RESULTS / "leakage_probe.csv")
        if d is None:
            done = 0
        else:
            d = d[d.arch.isin(["unet", "resunetpp"])]
            ok = (((d.scheme == "random_slice") & (d.seed < 6)) |
                  ((d.scheme == "z_blocked") & (d.z_K == 4) & (d.seed < 6)) |
                  ((d.scheme == "patient_lopo") & (d.seed < 10)))
            done = len(d[ok].drop_duplicates(["arch", "scheme", "seed"]))
    elif name == "qual":
        done = int(QUAL_NPZ.exists())
    else:
        raise KeyError(name)
    return min(int(done), total), total


def stage_done(name) -> bool:
    d, t = stage_progress(name)
    return d >= t


def _do_stage(name):
    if name == "faithful":
        csv = os.path.join(ROOT, "results", "faithful_runs.csv")
        for s in range(20):              # one seed per call, so faithful_histories.json is saved every seed
            if not _already_done(csv, dict(experiment="faithful", seed=s)):
                run_faithful(ROOT, n_seeds=s + 1, device=DEVICE)
    elif name == "gap":
        run_gap_decomposition(ROOT, n_seeds=12, device=DEVICE)
    elif name == "bench":
        run_arch_benchmark(ROOT, n_seeds=5, device=DEVICE)
    elif name == "splits":
        run_leakage_probe(ROOT, n_seeds=6, Ks=(4,), device=DEVICE, archs=("unet", "resunetpp"),
                          schemes=("random_slice", "z_blocked", "patient_lopo"))
    elif name == "tb10":
        out = RESULTS / "faithful_truebatch10_all.csv"
        for s in range(8):
            done = out.exists() and s in set(pd.read_csv(out).seed) and (RESULTS / f"tb10_history_seed{s}.csv").exists()
            if done:
                continue
            budget_check(f"tb10 seed {s}", "tb10", 20)
            t0 = time.time()
            run_tb10_seed(s)
            record_timing("tb10", time.time() - t0, 20)
    elif name == "qual":
        if not QUAL_NPZ.exists():
            budget_check("qualitative U-Net", "unet", 60)
            make_qualitative()


def run_stages(names) -> int:
    """0 = all complete, 3 = time budget reached (run again to continue), 1 = error."""
    if not data_ready():
        raise SystemExit("slices missing: the data preparation step did not complete")
    ensure_dirs()
    hours = float(os.environ.get("LUNGCT_BUDGET_HOURS", "1e6"))
    if hours < 1e5:
        log(f"stages {names}; new runs start only if they end before "
            f"{time.strftime('%H:%M', time.localtime(_deadline()))} (start + {hours:g} h)")
    else:
        log(f"stages {names}")
    for n in names:
        d, t = stage_progress(n)
        if d >= t:
            log(f"--- {n}: complete ({d}/{t})")
            continue
        log(f"\n--- {n}: {d}/{t} done -- {STAGES[n]['desc']}  [{time.strftime('%H:%M:%S')}]")
        try:
            _do_stage(n)
        except BudgetExhausted as e:
            log(f"\n*** time budget reached ({e}). Finished runs are saved; run the same command again to continue.")
            write_state()
            return 3
        d, t = stage_progress(n)
        log(f"--- {n}: {d}/{t} done  [{time.strftime('%H:%M:%S')}]")
        write_state()
    return 0


def status():
    banner("STATUS")
    for k, v in STAGES.items():
        d, t = stage_progress(k)
        log(f"  {k:9s} {d:3d}/{t:<3d} {'done' if d >= t else '':5s} {v['desc']}")
    spe = load_timing()
    if spe:
        log("  measured s/epoch: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(spe.items())))
    log(f"  running for {(time.time() - session_start()) / 3600:.2f} h")


def _worker(i, stages, budget_hours, logpath):
    """Forked child: one GPU, its own log file, exits with run_stages' code."""
    os.environ.update(CUDA_VISIBLE_DEVICES=str(i), LUNGCT_TAG=f"gpu{i}", LUNGCT_BUDGET_HOURS=str(budget_hours))
    if os.environ.get("LUNGCT_NO_CVD"):
        os.environ.pop("CUDA_VISIBLE_DEVICES")
    fh = open(logpath, "a", buffering=1)
    os.dup2(fh.fileno(), 1); os.dup2(fh.fileno(), 2)
    sys.stdout = sys.stderr = fh
    rc = 1
    try:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        rc = run_stages(stages)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        fh.flush()
        os._exit(rc)


def train_parallel(names, n_gpu, budget_hours) -> int:
    """Run the stages, shared between n_gpu GPUs (each stage stays on one GPU).
    0 = all complete, 3 = time budget reached, 1 = error."""
    os.environ["LUNGCT_BUDGET_HOURS"] = str(budget_hours)
    todo = [n for n in names if not stage_done(n)]
    if not todo:
        log("all requested stages complete")
        return 0
    if n_gpu <= 1 or torch.cuda.is_initialized():
        log("training on one GPU: " + ", ".join(todo))
        rc = run_stages(todo)
        status()
        return rc
    cost = lambda n: (stage_progress(n)[1] - stage_progress(n)[0]) * STAGES[n]["unit"]
    queues, loads = [[] for _ in range(n_gpu)], [0.0] * n_gpu
    for n in sorted(todo, key=cost, reverse=True):
        k = loads.index(min(loads)); queues[k].append(n); loads[k] += cost(n)
    queues = [sorted(q, key=list(STAGES).index) for q in queues if q]
    LOGS.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush(); sys.stderr.flush()
    kids = []
    for i, q in enumerate(queues):
        log(f"GPU {i}: {', '.join(q)}")
        lf = LOGS / f"train_gpu{i}.log"
        lf.touch()
        pos = lf.stat().st_size
        sys.stdout.flush()
        pid = os.fork()
        if pid == 0:
            _worker(i, q, budget_hours, lf)
        kids.append(dict(pid=pid, log=lf, pos=pos, i=i, rc=None))
    try:
        while any(k["rc"] is None for k in kids):
            for k in kids:
                with open(k["log"]) as f:
                    f.seek(k["pos"]); new = f.read(); k["pos"] = f.tell()
                for line in new.splitlines():
                    if line.strip():
                        log(f"[gpu{k['i']}] {line}")
                if k["rc"] is None:
                    pid, st = os.waitpid(k["pid"], os.WNOHANG)
                    if pid:
                        k["rc"] = os.waitstatus_to_exitcode(st)
            time.sleep(10)
        for k in kids:                                   # last lines
            with open(k["log"]) as f:
                f.seek(k["pos"])
                for line in f.read().splitlines():
                    if line.strip():
                        log(f"[gpu{k['i']}] {line}")
    except KeyboardInterrupt:
        for k in kids:
            if k["rc"] is None:
                os.kill(k["pid"], 15)
        raise
    codes = [k["rc"] for k in kids]
    write_state()
    status()
    if any(c not in (0, 3) for c in codes):
        log(f"!! a GPU worker failed (exit codes {codes}); see {LOGS}/train_gpu*.log")
        return 1
    return 0 if all(stage_done(n) for n in names) else 3


def package(drop_data=False):
    bundle = OUT / "results_bundle.zip"
    n = 0
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for d in (RESULTS, TABLES, FIGS, FIGS_PAPER, LOGS):
            for f in sorted(d.rglob("*")) if d.exists() else []:
                if f.is_file():
                    z.write(f, f.relative_to(OUT)); n += 1
        if STATE.exists():
            z.write(STATE, STATE.name); n += 1
    log(f"wrote {bundle} ({n} files, {bundle.stat().st_size / 1e6:.1f} MB; no CT data inside)")
    if drop_data and DATA.exists():
        shutil.rmtree(DATA)
        log(f"removed {DATA}")


def param_counts():
    return {k: sum(p.numel() for p in build(k).parameters()) for k in ARCHS}


# test hook (not used in normal runs): LUNGCT_FAKE_TRAIN=<module> replaces the GPU training with a stub
if os.environ.get("LUNGCT_FAKE_TRAIN"):
    import importlib
    class _NS:                                   # works as a module and inside a notebook cell
        def __getattr__(self, k): return globals()[k]
        def __setattr__(self, k, v): globals()[k] = v
    importlib.import_module(os.environ["LUNGCT_FAKE_TRAIN"]).patch(_NS())


# =============================================================================
# 9. STATISTICS, TABLES AND FIGURES
# =============================================================================
def run_analysis(force=False):
    """Statistics, tables and figures of the article.
    Writes tables/phase7_covid_*.csv, tables/phase7_covid_report.txt, figures/ and figures_paper/
    (fig4..fig13, article numbering). Bootstrap resampling uses a fixed random seed."""
    missing = [s for s in ("faithful", "gap", "bench", "splits") if not stage_done(s)]
    if missing and not force:
        log(f"analysis skipped: training not complete for {missing}")
        return 3
    fix_index_paths()
    banner("STEP 10  statistics, tables and figures")

    import glob
    import os
    import sys
    import numpy as np
    import pandas as pd
    from scipy import stats
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import json, tifffile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.dpi': 110, 'font.size': 9, 'axes.grid': True, 'grid.alpha': .3})
    C = {'unet': '#4c72b0', 'attn_unet': '#dd8452', 'resunet': '#55a868', 'resunetpp': '#c44e52'}

    def save(fig, name):
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
        plt.close(fig)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    BASE = str(OUT)
    RES, IDX, TAB, FIG = str(RESULTS), str(INDEX), str(TABLES), str(FIGS)
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    RNG = np.random.default_rng(20260908)            # same seed as the original analysis
    TOST_MARGIN, SPLIT_MARGIN = 0.02, 0.03

    _lines: list[str] = []
    def P(s=""):
        print(s); _lines.append(str(s))


    def boot_ci(x, fn=np.mean, n=10000, a=0.05):
        x = np.asarray(x, float)
        bs = [fn(RNG.choice(x, x.size, replace=True)) for _ in range(n)]
        return float(fn(x)), float(np.percentile(bs, 100*a/2)), float(np.percentile(bs, 100*(1-a/2)))


    def paired_boot_ci(d, n=10000, a=0.05):
        return boot_ci(d, np.mean, n, a)


    def wilson(k, n, z=1.96):
        p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
        h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
        return max(0, c-h), min(1, c+h)


    def holm(pvals):
        p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
        adj = np.empty(m); run = 0.0
        for i, idx in enumerate(order):
            run = max(run, (m - i) * p[idx]); adj[idx] = min(run, 1.0)
        return adj


    P("="*78); P("PHASE 7 STATISTICAL ANALYSIS -- COVID-19-CT-Seg re-run (10 patients, 267 slices)"); P("="*78)

    idx_all = pd.read_csv(IDX)
    print(len(idx_all), 'slices,', idx_all.patient_id.nunique(), 'patients')



    P("\n\n########## A. O1 -- baseline recipe, seed variability ##########")
    acc = pd.read_csv(f"{RES}/faithful_runs.csv")
    m, lo, hi = boot_ci(acc.heldout_dice)
    kc = int((acc.heldout_dice < 0.80).sum()); wl, wh = wilson(kc, len(acc))
    P(f"\nGradient-accumulation engine (micro-batches of 4, 3 per step -> 12 slices per optimizer step), n={len(acc)} seeds")
    P(f"  held-out Dice@0.5 : mean {m:.4f}  95%CI [{lo:.4f}, {hi:.4f}]  SD {acc.heldout_dice.std():.4f}")
    P(f"  range [{acc.heldout_dice.min():.4f}, {acc.heldout_dice.max():.4f}]  median {acc.heldout_dice.median():.4f}")
    P(f"  collapses (Dice<0.80): {kc}/{len(acc)}  (Wilson 95%CI [{wl:.2f}, {wh:.2f}])")
    P(f"  held-out soft Dice : mean {acc.heldout_soft_dice.mean():.4f}  SD {acc.heldout_soft_dice.std():.4f}")
    P(f"  held-out accuracy  : mean {acc.heldout_acc.mean():.4f}  SD {acc.heldout_acc.std():.4f}")
    P(f"  final-epoch train loss (the 'reported-like' row): mean {acc.reportedlike_train_loss.mean():.4f}")
    P("  Literal batch 10 (8 seeds): see section G.")
    pd.DataFrame({"quantity": ["n", "dice_mean", "ci_lo", "ci_hi", "dice_sd", "dice_min", "dice_max",
                               "collapse_k", "soft_dice_mean", "acc_mean"],
                  "value": [len(acc), m, lo, hi, acc.heldout_dice.std(), acc.heldout_dice.min(),
                            acc.heldout_dice.max(), kc, acc.heldout_soft_dice.mean(), acc.heldout_acc.mean()]}
                 ).to_csv(f"{TAB}/phase7_covid_A_o1.csv", index=False)



    # Figure: O1 training curves (monitored validation loss and soft Dice, 20 seeds)
    H = json.load(open(f"{RES}/faithful_histories.json"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for s, h in sorted(H.items(), key=lambda kv: int(kv[0])):
        e = [r["epoch"] for r in h]
        ax[0].plot(e, [r["mon_loss"] for r in h], lw=.8, alpha=.7)
        ax[1].plot(e, [r["mon_soft_dice"] for r in h], lw=.8, alpha=.7)
    ax[0].set_yscale("log"); ax[0].set(xlabel="epoch", ylabel="validation loss (log)", title="A  Validation loss, accumulation (20 seeds)")
    ax[1].set(xlabel="epoch", ylabel="validation soft Dice", ylim=(0, 1), title="B  Validation soft Dice")
    save(fig, "covid_fig_o1_curves")

    # Figure: network-input distribution, /255 vs lung window (24 slices pooled)
    ids = idx_all.sort_values("img_id").iloc[::11]["image_path"][:24]
    raw = np.concatenate([tifffile.imread(p).ravel() for p in ids]).astype(np.float32)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    x1 = raw / 255.0
    ax[0].hist(x1, bins=200, color="#c44e52"); ax[0].set_yscale("log")
    ax[0].set(title=f"A  input after image/255  range [{x1.min():.1f}, {x1.max():.1f}]", xlabel="network input value", ylabel="pixels")
    x2 = (np.clip(raw, -1350, 150) + 1350) / 1500
    ax[1].hist(x2, bins=200, color="#4c72b0"); ax[1].set_yscale("log")
    ax[1].set(title="B  input after lung-window scaling  [0, 1]", xlabel="network input value")
    save(fig, "covid_fig_input_distribution")



    P("\n\n########## B. O2 -- progressive protocol (4 arms, seed-paired) ##########")
    gd = pd.read_csv(f"{RES}/gap_decomposition.csv")
    arms = ["A_faithful", "B_heldout_thresh", "C_hu_window", "D_augmentation"]
    rows = []
    for a in arms:
        s = gd.loc[gd.arm_name == a, "heldout_dice"]
        mm, l, h = boot_ci(s)
        rows.append(dict(arm=a, n=len(s), dice_mean=mm, dice_median=s.median(), ci_lo=l, ci_hi=h,
                         dice_sd=s.std(), dice_min=s.min(), collapse_lt80=int((s < 0.80).sum())))
    o2 = pd.DataFrame(rows)
    P("\nPer-arm held-out Dice:")
    for r in o2.itertuples():
        P(f"  {r.arm:18s} mean {r.dice_mean:.4f}  median {r.dice_median:.4f}  95%CI [{r.ci_lo:.4f},{r.ci_hi:.4f}]  "
          f"SD {r.dice_sd:.4f}  min {r.dice_min:.4f}  collapse {r.collapse_lt80}/{r.n}")

    P("\nPaired step deltas (same seed; Wilcoxon signed-rank + paired bootstrap 95% CI, Holm):")
    piv = gd.pivot_table(index="seed", columns="arm_name", values="heldout_dice")
    steps = [("A_faithful", "B_heldout_thresh"), ("B_heldout_thresh", "C_hu_window"),
             ("C_hu_window", "D_augmentation"), ("A_faithful", "D_augmentation")]
    brows = []
    for a, b in steps:
        d = (piv[b] - piv[a]).dropna()
        md, l, h = paired_boot_ci(d.values)
        pv = stats.wilcoxon(piv[b].values, piv[a].values).pvalue
        brows.append(dict(step=f"{a}->{b}", delta_mean=md, ci_lo=l, ci_hi=h, wilcoxon_p=pv,
                          sd_before=piv[a].std(), sd_after=piv[b].std(), n_improved=int((d > 0).sum()), n=len(d)))
    o2steps = pd.DataFrame(brows)
    o2steps["holm_p"] = np.r_[holm(o2steps.wilcoxon_p[:3]), np.nan]   # Holm over the 3 consecutive steps
    for r in o2steps.itertuples():
        hp = "" if np.isnan(r.holm_p) else f" (Holm {r.holm_p:.3g})"
        P(f"  {r.step:34s} Δ {r.delta_mean:+.4f}  95%CI [{r.ci_lo:+.4f},{r.ci_hi:+.4f}]  "
          f"p={r.wilcoxon_p:.3g}{hp}  improved {r.n_improved}/{r.n}  SD {r.sd_before:.4f}->{r.sd_after:.4f}")

    P("\nAcross-seed variability (Levene, median-centred) and SD ratio with bootstrap 95% CI:")
    vrows = []
    for a, b in [("A_faithful", "B_heldout_thresh"), ("A_faithful", "C_hu_window"), ("B_heldout_thresh", "C_hu_window")]:
        va, vb = piv[a].dropna().values, piv[b].dropna().values
        rr = [RNG.choice(va, va.size).std(ddof=1) / max(RNG.choice(vb, vb.size).std(ddof=1), 1e-9)
              for _ in range(10000)]
        lev = stats.levene(va, vb, center="median")
        ratio = va.std(ddof=1) / vb.std(ddof=1)
        P(f"  {a} vs {b}: SD {va.std(ddof=1):.4f} vs {vb.std(ddof=1):.4f}  ratio {ratio:.2f}x "
          f"[{np.percentile(rr, 2.5):.2f}, {np.percentile(rr, 97.5):.2f}]  Levene p={lev.pvalue:.3g}")
        vrows.append(dict(pair=f"{a} vs {b}", sd_a=va.std(ddof=1), sd_b=vb.std(ddof=1), ratio=ratio,
                          ratio_ci_lo=np.percentile(rr, 2.5), ratio_ci_hi=np.percentile(rr, 97.5), levene_p=lev.pvalue))
    o2.to_csv(f"{TAB}/phase7_covid_B_o2_arms.csv", index=False)
    o2steps.to_csv(f"{TAB}/phase7_covid_B_o2_steps.csv", index=False)
    pd.DataFrame(vrows).to_csv(f"{TAB}/phase7_covid_B_o2_variance.csv", index=False)



    # Figure: progressive protocol (12 seeds per arm) + seed forest incl. O1
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"wspace": .35})
    lab = ["A\n/255, last-epoch", "B\n+best-epoch\n+tuned thr", "C\n+HU window", "D\n+augment"]
    for i, a in enumerate(arms):
        v = gd.loc[gd.arm_name == a, "heldout_dice"].values
        ax[0].scatter(np.full(v.size, i) + RNG.uniform(-.12, .12, v.size), v, s=18, alpha=.75)
        ax[0].hlines(v.mean(), i-.25, i+.25, color="k", lw=2)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(lab, fontsize=8)
    ax[0].set(ylabel="held-out Dice @thr (12 seeds)", title="A  Progressive protocol")
    groups = [("O1 accum. (20)", acc.heldout_dice.values)] + [(f"O2 {a[0]} (12)", gd.loc[gd.arm_name == a, "heldout_dice"].values) for a in arms]
    for i, (g, v) in enumerate(groups):
        ax[1].scatter(v, np.full(v.size, len(groups)-1-i) + RNG.uniform(-.15, .15, v.size), s=14, alpha=.7)
        ax[1].vlines(v.mean(), len(groups)-1-i-.3, len(groups)-1-i+.3, color="k", lw=2)
    ax[1].set_yticks(range(len(groups))); ax[1].set_yticklabels([g for g, _ in groups][::-1])
    ax[1].set(xlabel="held-out Dice @0.5", title="B  Distribution of run outcomes")
    save(fig, "covid_fig_o2_protocol")



    P("\n\n########## C. O3 -- architecture comparison & equivalence ##########")
    pid = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/pid_*_seed*.csv")], ignore_index=True)
    pim = pid.groupby(["arch", "img_id"]).dice.mean().reset_index()
    wide = pim.pivot(index="img_id", columns="arch", values="dice").dropna()
    archs = sorted(wide.columns)
    ab = pd.read_csv(f"{RES}/arch_benchmark.csv")
    rm = ab.groupby("arch").agg(dice=("heldout_dice", "mean"), sd=("heldout_dice", "std"), iou=("heldout_iou", "mean"),
                                acc=("heldout_acc", "mean"), ece=("heldout_ece", "mean"), secs=("secs", "mean"))
    P(f"\nn images (held out at least once in every architecture) = {len(wide)} ; architectures = {archs}")
    P("\nRun-level (5 seeds each):")
    for a in archs:
        r = rm.loc[a]
        P(f"  {a:12s} Dice {r.dice:.4f} +/- {r.sd:.4f}  IoU {r.iou:.4f}  acc {r.acc:.4f}  ECE {r.ece:.4f}  {r.secs:.0f} s/run")
    fr = stats.friedmanchisquare(*[wide[a].values for a in archs])
    ranks = wide[archs].rank(axis=1, ascending=False).mean()
    k, N = len(archs), len(wide)
    cd = 2.569 * np.sqrt(k*(k+1)/(6*N))            # Nemenyi q_0.05 for k=4
    P(f"\nFriedman (per-image, k={k}, n={N}): chi2={fr.statistic:.3f}  p={fr.pvalue:.4g}")
    P("  mean ranks: " + "  ".join(f"{a} {ranks[a]:.2f}" for a in archs) + f"   Nemenyi CD = {cd:.3f}")
    P(f"\nPairwise: paired bootstrap Δ (per-image Dice), Wilcoxon (Holm), TOST at ±{TOST_MARGIN} on the 90% CI:")
    prs = []
    for i in range(k):
        for j in range(i+1, k):
            a, b = archs[i], archs[j]
            d = (wide[a] - wide[b]).values
            md, l90, h90 = paired_boot_ci(d, a=0.10)
            _, l95, h95 = paired_boot_ci(d, a=0.05)
            prs.append(dict(pair=f"{a} vs {b}", delta=md, ci90_lo=l90, ci90_hi=h90, ci95_lo=l95, ci95_hi=h95,
                            wilcoxon_p=stats.wilcoxon(wide[a].values, wide[b].values).pvalue,
                            rank_diff=abs(ranks[a]-ranks[b]),
                            tost_equivalent=bool(l90 > -TOST_MARGIN and h90 < TOST_MARGIN)))
    o3 = pd.DataFrame(prs); o3["holm_p"] = holm(o3.wilcoxon_p); o3["nemenyi_sig"] = o3.rank_diff > cd
    for r in o3.itertuples():
        P(f"  {r.pair:24s} Δ {r.delta:+.4f}  90%CI [{r.ci90_lo:+.4f},{r.ci90_hi:+.4f}]  p={r.wilcoxon_p:.3g} "
          f"(Holm {r.holm_p:.3g})  Nemenyi sig: {r.nemenyi_sig}  TOST equiv: {r.tost_equivalent}")
    P(f"\n  All pairs TOST-equivalent at ±{TOST_MARGIN}: {bool(o3.tost_equivalent.all())}")
    P(f"  max |Δ| = {o3.delta.abs().max():.4f};  ResUNet++ / U-Net time ratio = {rm.loc['resunetpp','secs']/rm.loc['unet','secs']:.2f}x")
    o3.to_csv(f"{TAB}/phase7_covid_C_o3_pairwise.csv", index=False)
    rm.assign(mean_rank=ranks).to_csv(f"{TAB}/phase7_covid_C_o3_archs.csv")



    # Figure: per-image Dice by architecture with equivalence band + critical-difference diagram
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].boxplot([wide[a].values for a in archs], showfliers=True, flierprops=dict(ms=3))
    gm = np.median(wide.values)   # median: a few near-empty edge slices drag the mean to ~0.95
    ax[0].axhspan(gm - TOST_MARGIN, gm + TOST_MARGIN, color="grey", alpha=.2, label="±0.02 equivalence band (around median)")
    ax[0].set_xticks(range(1, k+1)); ax[0].set_xticklabels(archs)
    ax[0].set(ylabel="per-image Dice (mean over 5 seeds)", title=f"A  Architectures (n={N} images)"); ax[0].legend(fontsize=7, loc="lower left")
    ax[1].set_xlim(1, k); ax[1].set_ylim(-1, len(archs)); ax[1].invert_xaxis(); ax[1].grid(False); ax[1].set_yticks([])
    for i, a in enumerate(ranks.sort_values().index):
        ax[1].plot(ranks[a], 0, "o", color=C[a]); ax[1].text(ranks[a], i + .4, f"{a}\n({ranks[a]:.2f})", ha="center", fontsize=8)
        ax[1].vlines(ranks[a], 0, i + .35, color=C[a], lw=.8)
    ax[1].hlines(-.5, ranks.min(), ranks.min() + cd, color="k", lw=3); ax[1].text(ranks.min() + cd/2, -.9, f"CD = {cd:.2f}", ha="center")
    ax[1].set(xlabel="mean rank (Friedman + Nemenyi)", title="B  Critical-difference diagram")
    save(fig, "covid_fig_o3_architectures")



    P("\n\n########## D. O5 -- failure-mode regression (per-image Dice ~ covariates) ##########")
    idx = pd.read_csv(IDX)
    df = pid.merge(idx[["img_id", "patient_id", "z_norm", "lung_volume_fraction", "lung_mean_hu"]], on="img_id")
    df["abs_z_dev"] = (df.z_norm - 0.5).abs()
    covs = ["lung_volume_fraction", "lung_mean_hu", "abs_z_dev"]
    for c in covs:
        df[c+"_z"] = (df[c] - df[c].mean()) / df[c].std()
    df["_y"] = df.dice.clip(1e-4, 1-1e-4)
    terms = [c+"_z" for c in covs]
    drows = []
    for label, groups in [("image", df.img_id), ("patient", df.patient_id)]:
        fit = smf.glm("_y ~ " + " + ".join(terms), data=df, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
        ci = fit.conf_int(); adj = holm([fit.pvalues[t] for t in terms])
        P(f"\nFractional-response GLM (logit), cluster-robust by {label}; n_obs={len(df)}, "
          f"n_images={df.img_id.nunique()}, n_patients={df.patient_id.nunique()}:")
        for t, ap in zip(terms, adj):
            P(f"  {t:26s} beta {fit.params[t]:+.3f}  95%CI [{ci.loc[t,0]:+.3f},{ci.loc[t,1]:+.3f}]  "
              f"p={fit.pvalues[t]:.3g} (Holm {ap:.3g})")
            drows.append(dict(cluster=label, term=t, beta=fit.params[t], ci_lo=ci.loc[t, 0], ci_hi=ci.loc[t, 1],
                              p=fit.pvalues[t], holm_p=ap))
    pd.DataFrame(drows).to_csv(f"{TAB}/phase7_covid_D_o5_regression.csv", index=False)
    P("\nTertile means of image-level Dice (averaged over archs + seeds):")
    img = df.groupby("img_id").agg(dice=("dice", "mean"), **{c: (c, "first") for c in covs})
    trows = []
    for c in covs:
        q = pd.qcut(img[c], 3, labels=["low", "mid", "high"])
        g = img.groupby(q, observed=True).dice.agg(["mean", "count"])
        P(f"  {c}: " + "  ".join(f"{lv} {r['mean']:.4f} (n={int(r['count'])})" for lv, r in g.iterrows()))
        trows += [dict(covariate=c, tertile=lv, mean_dice=r["mean"], n=int(r["count"])) for lv, r in g.iterrows()]
    pd.DataFrame(trows).to_csv(f"{TAB}/phase7_covid_D_o5_tertiles.csv", index=False)
    pp = df.groupby("patient_id").dice.agg(["mean", "min", "count"])
    P("\nPer-patient mean held-out Dice (O3 pooled):")
    for p_, r in pp.iterrows():
        P(f"  {p_:18s} mean {r['mean']:.4f}  min {r['min']:.4f}  (obs {int(r['count'])})")
    pp.to_csv(f"{TAB}/phase7_covid_D_per_patient.csv")



    # Figure: residual per-image Dice vs covariates (red = binned mean) + per-patient Dice
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4), gridspec_kw={"wspace": .3})
    for a_, c, lbl in zip(ax[:3], covs, ["lung area fraction", "mean lung HU", "|z_norm - 0.5| (within-patient)"]):
        a_.scatter(img[c], img.dice, s=8, alpha=.5)
        b = pd.qcut(img[c], 6); bm = img.groupby(b, observed=True).agg(x=(c, "mean"), y=("dice", "mean"))
        a_.plot(bm.x, bm.y, "r-o", ms=3); a_.set(xlabel=lbl, ylim=(-.02, 1.02))
    ax[0].set_ylabel("per-image Dice")
    ax[3].bar(range(len(pp)), pp["mean"], color="#4c72b0")
    ax[3].set_xticks(range(len(pp))); ax[3].set_xticklabels([p[-2:] for p in pp.index], fontsize=8)
    ax[3].set(ylim=(.85, 1), xlabel="patient (coronacases_0##)", ylabel="mean per-image Dice", title="per patient (O3 pooled)")
    save(fig, "covid_fig_o5_failure_modes")

    # Figure: worst per-image cases -- how many near-empty predictions sit at lung apex/base
    worst = img.sort_values("dice").head(10).join(idx_all.set_index("img_id")[["patient_id", "z_norm", "lung_area_px"]])
    print("\nworst images (mean per-image Dice):\n" + worst.to_string())



    QNPZ = str(QUAL_NPZ)
    if not os.path.exists(QNPZ):   # written by 09_make_qualitative.py
        print("no", QNPZ, "-> Figure 12 skipped; run 09_make_qualitative.py to create it")
    else:
        q = np.load(QNPZ, allow_pickle=True)
        qid, qimg, qgt, qpr, thr = [str(i) for i in q["ids"]], q["img"], q["gt"] > .5, q["pred"] > float(q["thr"]), float(q["thr"])
        qd = np.array([2*(p & g).sum() / (p.sum() + g.sum() + 1e-7) for p, g in zip(qpr, qgt)])
        meta = idx_all.set_index("img_id").loc[qid].reset_index()
        meta["dice"], meta["gt_frac"] = qd, qgt.reshape(len(qid), -1).mean(1)
        ok = meta[meta.gt_frac >= .02]
        pick = [("typical", (ok.dice - ok.dice.median()).abs().idxmin()),
                ("densest lung", ok.lung_mean_hu.idxmax()),
                ("worst (well-formed mask)", ok.dice.idxmin())]
        fig, ax = plt.subplots(len(pick), 3, figsize=(9, 3 * len(pick)))
        for r, (name, i) in enumerate(pick):
            im = np.clip(qimg[i], -1350, 150)
            for c, (ttl, show) in enumerate([("CT (lung window)", None), ("ground truth", qgt[i]), ("prediction", qpr[i])]):
                a = ax[r, c]; a.imshow(im, cmap="gray"); a.axis("off")
                if c >= 1: a.contour(qgt[i], [.5], colors="lime", linewidths=.8, linestyles=":" if c == 2 else "-")
                if c == 2: a.contour(qpr[i], [.5], colors="red", linewidths=.8)
                a.set_title(ttl if r == 0 else "", fontsize=9)
            m = meta.loc[i]
            ax[r, 0].text(-.05, .5, f"{name}\n{m.patient_id[-3:]} z={m.z}\nHU {m.lung_mean_hu:.0f}\nDice {m.dice:.3f}",
                          transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=8)
        save(fig, "covid_fig_qualitative")
        print(f"threshold {thr:.2f}; held-out slices {len(qid)}; mean Dice {qd.mean():.4f}; slices with empty prediction: {(qpr.reshape(len(qid), -1).sum(1) == 0).sum()}")
        print(meta.sort_values("dice")[["img_id", "patient_id", "z_norm", "gt_frac", "lung_mean_hu", "dice"]].head(8).to_string())



    P("\n\n########## E. O6 -- split sensitivity: random vs Z-blocked vs leave-one-patient-out ##########")
    lp = pd.read_csv(f"{RES}/leakage_probe.csv")
    P("\nPer (arch, scheme) held-out Dice:")
    srows = []
    for (a, sch), s in lp.groupby(["arch", "scheme"]).heldout_dice:
        mm, l, h = boot_ci(s.values)
        P(f"  {a:10s} {sch:13s} mean {mm:.4f}  95%CI [{l:.4f},{h:.4f}]  SD {s.std():.4f}  min {s.min():.4f}  n={len(s)}")
        srows.append(dict(arch=a, scheme=sch, n=len(s), mean=mm, ci_lo=l, ci_hi=h, sd=s.std(), min=s.min()))
    pd.DataFrame(srows).to_csv(f"{TAB}/phase7_covid_E_o6_schemes.csv", index=False)

    P(f"\nContrasts (random_slice minus other scheme; pre-specified practical margin {SPLIT_MARGIN}):")
    e_rows = []
    for a in sorted(lp.arch.unique()):
        sub = lp[lp.arch == a]
        rnd = sub[sub.scheme == "random_slice"].set_index("seed").heldout_dice
        zb = sub[sub.scheme == "z_blocked"].set_index("seed").heldout_dice
        lo_ = sub[sub.scheme == "patient_lopo"].heldout_dice.values
        d = (rnd - zb).dropna()
        md, l, h = paired_boot_ci(d.values)
        pz = stats.wilcoxon(rnd.loc[d.index], zb.loc[d.index]).pvalue
        P(f"  {a:10s} random - z_blocked    Δ {md:+.4f}  95%CI [{l:+.4f},{h:+.4f}]  paired Wilcoxon p={pz:.3g}  "
          f"within margin: {bool(l > -SPLIT_MARGIN and h < SPLIT_MARGIN)}")
        e_rows.append(dict(arch=a, contrast="random - z_blocked", paired=True, delta=md, ci_lo=l, ci_hi=h, p=pz,
                           within_margin=bool(l > -SPLIT_MARGIN and h < SPLIT_MARGIN)))
        bs = [RNG.choice(rnd.values, rnd.size).mean() - RNG.choice(lo_, lo_.size).mean() for _ in range(10000)]
        md2 = rnd.mean() - lo_.mean(); l2, h2 = np.percentile(bs, [2.5, 97.5])
        pm = stats.mannwhitneyu(rnd.values, lo_).pvalue
        lev = stats.levene(rnd.values, lo_, center="median").pvalue
        P(f"  {a:10s} random - patient_lopo Δ {md2:+.4f}  95%CI [{l2:+.4f},{h2:+.4f}]  Mann-Whitney p={pm:.3g}  "
          f"SD {rnd.std():.4f} vs {lo_.std():.4f} (x{lo_.std()/rnd.std():.1f}, Levene p={lev:.3g})  "
          f"within margin: {bool(l2 > -SPLIT_MARGIN and h2 < SPLIT_MARGIN)}")
        e_rows.append(dict(arch=a, contrast="random - patient_lopo", paired=False, delta=md2, ci_lo=l2, ci_hi=h2, p=pm,
                           sd_random=rnd.std(), sd_lopo=lo_.std(), levene_p=lev,
                           within_margin=bool(l2 > -SPLIT_MARGIN and h2 < SPLIT_MARGIN)))
    pd.DataFrame(e_rows).to_csv(f"{TAB}/phase7_covid_E_o6_contrasts.csv", index=False)

    idx_p = sorted(idx.patient_id.unique())
    lopo = lp[lp.scheme == "patient_lopo"].assign(patient=lambda x: [idx_p[s % len(idx_p)] for s in x.seed])
    P("\nLOPO per held-out patient (Dice):")
    w = lopo.pivot_table(index="patient", columns="arch", values="heldout_dice")
    for p_, r in w.iterrows():
        P(f"  {p_:18s} " + "  ".join(f"{a} {r[a]:.4f}" for a in w.columns))
    w.to_csv(f"{TAB}/phase7_covid_E_o6_lopo_per_patient.csv")



    # Figure: split sensitivity, incl. leave-one-patient-out, and LOPO Dice per held-out patient
    order = ["random_slice", "z_blocked", "patient_lopo"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for j, a in enumerate(["unet", "resunetpp"]):
        for i, sch in enumerate(order):
            v = lp[(lp.arch == a) & (lp.scheme == sch)].heldout_dice.values
            x = i + (j - .5) * .35
            ax[0].scatter(np.full(v.size, x) + RNG.uniform(-.06, .06, v.size), v, s=16, color=C[a], alpha=.75,
                          label=a if i == 0 else None)
            ax[0].hlines(v.mean(), x - .12, x + .12, color="k", lw=2)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["random slice\n(6 seeds)", "Z-blocked K=4\n(6 seeds)", "leave-one-patient-out\n(10 folds)"])
    ax[0].set(ylabel="held-out Dice @thr", title="A  Split sensitivity"); ax[0].legend(fontsize=8)
    xx = np.arange(len(w))
    for j, a in enumerate(["unet", "resunetpp"]):
        ax[1].bar(xx + (j - .5) * .38, w[a], width=.38, color=C[a], label=a)
    ax[1].set_xticks(xx); ax[1].set_xticklabels([p[-3:] for p in w.index])
    ax[1].set(ylim=(.94, 1), xlabel="held-out patient (coronacases_###)", ylabel="Dice", title="B  LOPO: Dice per held-out patient")
    ax[1].legend(fontsize=8)
    save(fig, "covid_fig_o6_split_sensitivity")



    # Article figures, numbered as in the article
    PF = str(FIGS_PAPER)
    os.makedirs(PF, exist_ok=True)
    def psave(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(PF, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
        plt.close(fig)

    # Figure 4 + Figure 5: literal batch 10 (only once the 8-seed run exists)
    TB = RES                                  # literal-batch-10 results live with the other results
    tb_csv = os.path.join(TB, "faithful_truebatch10_all.csv")
    if os.path.exists(tb_csv):
        tb = pd.read_csv(tb_csv).sort_values("seed")
        hist10 = {s: pd.read_csv(os.path.join(TB, f"tb10_history_seed{s}.csv")) for s in tb.seed}
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for s, h in hist10.items():
            ax[0].plot(h.epoch, h.val_loss, label=f"seed {s}")
            ax[1].plot(h.epoch, h.val_dice_thr)
        ax[0].set_yscale("log")
        ax[0].set(xlabel="epoch", ylabel="validation loss (log)", title="A  Validation loss, true batch=10")
        ax[0].legend(fontsize=7, ncol=2)
        ax[1].set(xlabel="epoch", ylabel="validation Dice @0.5", ylim=(0, 1), title="B  Validation Dice, true batch=10")
        psave(fig, "fig4_tb10_curves")

        fig, ax = plt.subplots(figsize=(4.8, 4))
        ax.scatter(tb.heldout_Dice_thr0p5, tb.best_heldout_Dice_thr, s=30)
        for r in tb.itertuples():
            ax.annotate(f"s{r.seed}", (r.heldout_Dice_thr0p5, r.best_heldout_Dice_thr), fontsize=7,
                        xytext=(3, 2), textcoords="offset points")
        lo = min(tb.heldout_Dice_thr0p5.min(), tb.best_heldout_Dice_thr.min()) - .01
        ax.plot([lo, 1], [lo, 1], "k:", lw=.8)
        ax.set(xlabel="held-out Dice, FINAL epoch (as reported)", ylabel="held-out Dice, BEST epoch",
               title=f"True batch=10: last-epoch reporting\nvs best achievable ({len(tb)} seeds)")
        psave(fig, "fig5_best_vs_final")

        f10, b10 = tb.heldout_Dice_thr0p5, tb.best_heldout_Dice_thr
        m10, l10, h10 = boot_ci(f10)
        k10 = int((f10 < .8).sum()); w10 = wilson(k10, len(tb))
        spikes = sum((h.val_loss[h.epoch <= 10] > 1).any() for h in hist10.values())
        learned = {s: h for s, h in hist10.items() if (h.val_dice_thr > .5).any()}
        exc = sum((h.loc[(h.val_dice_thr > .5).idxmax():, "val_loss"] > .3).any() for h in learned.values())
        print(f"literal batch 10 (n={len(tb)}): final {m10:.4f} +/- {f10.std():.4f}  95%CI [{l10:.3f}, {h10:.3f}]  "
              f"range [{f10.min():.4f}, {f10.max():.4f}]")
        print(f"  collapses {k10}/{len(tb)} (Wilson {w10[0]:.2f}-{w10[1]:.2f}); best epoch {b10.mean():.4f} +/- {b10.std():.4f} "
              f"min {b10.min():.4f}; best-final mean {(b10 - f10).mean():.4f} max {(b10 - f10).max():.4f}")
        print(f"  SD ratio batch10 / accumulation = {f10.std() / acc.heldout_dice.std():.1f}x; "
              f"val-loss spikes > 1 in the first 10 epochs: {spikes}/{len(tb)} seeds; "
              f"excursions > 0.3 after Dice > 0.5: {exc}/{len(learned)} seeds; "
              f"Levene p = {stats.levene(f10, acc.heldout_dice, center='median').pvalue:.3g}")
    else:
        tb = None
        print("literal batch 10 not available yet -> Figures 4 and 5 skipped")

    # Figure 6: input distribution
    from skimage.transform import resize as _rs
    ids7 = idx_all.sort_values("img_id").iloc[::11]["image_path"][:24]
    raw7 = np.concatenate([_rs(tifffile.imread(p).astype(np.float32), (256, 256), order=1, preserve_range=True,
                               anti_aliasing=True).ravel() for p in ids7])
    x1 = raw7 / 255.0
    x2 = (np.clip(raw7, -1350, 150) + 1350) / 1500
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].hist(x1, bins=200, color="#c44e52"); ax[0].set_yscale("log")
    ax[0].set(title="A  input after  image / 255", xlabel="network input value", ylabel="pixels")
    ax[0].text(.97, .95, f"range [{x1.min():.1f}, {x1.max():.1f}]\nmean {x1.mean():.2f}  sign-changing",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=8)
    ax[1].hist(x2, bins=200, color="#4c72b0"); ax[1].set_yscale("log")
    ax[1].set(title="B  input after  lung-window scaling", xlabel="network input value")
    ax[1].text(.03, .95, "range [0, 1]\nbounded", transform=ax[1].transAxes, va="top", fontsize=8)
    fig.suptitle("Distribution of network inputs (24 slices pooled)", fontsize=9)
    psave(fig, "fig6_input_distribution")

    # Figure 7: progressive protocol
    fig, ax = plt.subplots(figsize=(6.5, 4))
    lab8 = ["A\n/255, last-epoch", "B\n+best-epoch\n+tuned thr", "C\n+HU window", "D\n+augment"]
    for i, a in enumerate(arms):
        v = gd.loc[gd.arm_name == a, "heldout_dice"].values
        ax.scatter(np.full(v.size, i) + RNG.uniform(-.12, .12, v.size), v, s=20, alpha=.8)
        ax.hlines(v.mean(), i - .25, i + .25, color="k", lw=2)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab8, fontsize=8)
    ax.set(ylabel="held-out Dice @thr (12 seeds)", title="Progressive protocol (12 matched seeds per arm)")
    psave(fig, "fig7_progressive_protocol")

    # Figure 8: distribution of run outcomes across the study
    groups9 = [("O1 accum. (20)", acc.heldout_dice.values)]
    if tb is not None:
        groups9.append((f"O1 batch10 ({len(tb)})", tb.heldout_Dice_thr0p5.values))
    groups9 += [(f"O2 {a[0]} (12)", gd.loc[gd.arm_name == a, "heldout_dice"].values) for a in arms]
    n9 = len(groups9)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (g, v) in enumerate(groups9):
        y = n9 - 1 - i
        ax.scatter(v, np.full(v.size, y) + RNG.uniform(-.15, .15, v.size), s=16, alpha=.75)
        ax.vlines(v.mean(), y - .3, y + .3, color="k", lw=2)
    ax.set_yticks(range(n9)); ax.set_yticklabels([g for g, _ in groups9][::-1])
    ax.set(xlabel="held-out Dice @0.5", title="Distribution of run outcomes across the study")
    psave(fig, "fig8_run_outcomes")

    # Figure 9: architecture comparison
    order10 = ["unet", "attn_unet", "resunet", "resunetpp"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.boxplot([wide[a].values for a in order10], flierprops=dict(ms=3))
    gm10 = np.median(wide.values)
    ax.axhspan(gm10 - TOST_MARGIN, gm10 + TOST_MARGIN, color="grey", alpha=.2, label="±0.02 equivalence band")
    ax.set_xticks(range(1, 5)); ax.set_xticklabels(["unet", "attn unet", "resunet", "resunetpp"])
    ttl10 = "Architecture comparison — all pairs equivalent (TOST, ±0.02)" if o3.tost_equivalent.all() else "Architecture comparison"
    ax.set(ylabel="per-image Dice (mean over 5 seeds)", title=ttl10)
    ax.legend(fontsize=7, loc="lower left")
    psave(fig, "fig9_architectures")

    # Figure 10: critical-difference diagram
    rs = ranks.sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.set_xlim(4.2, .8); ax.set_ylim(-2.3, 1.6); ax.axis("off")
    ax.hlines(0, 1, 4, color="k", lw=1)
    for t in range(1, 5):
        ax.vlines(t, -.06, .06, color="k"); ax.text(t, .15, str(t), ha="center", fontsize=8)
    for j, (a, r) in enumerate(rs.items()):
        yy = -.35 - .45 * j                     # one label level per method: no overlap
        ax.plot(r, 0, "o", color=C[a]); ax.vlines(r, yy + .05, 0, color=C[a], lw=.8)
        ax.text(r, yy, f"{a.replace('_', ' ')}\n({r:.2f})", ha="center", va="top", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=1), zorder=3)
    ax.hlines(1.1, 1, 1 + cd, color="k", lw=3); ax.text(1 + cd / 2, 1.25, f"CD = {cd:.2f}", ha="center", fontsize=8)
    bar_y = .45
    for i in range(len(rs)):               # maximal groups whose rank range is within CD
        j = i
        while j + 1 < len(rs) and rs.iloc[j + 1] - rs.iloc[i] <= cd:
            j += 1
        if j > i and (i == 0 or rs.iloc[j] - rs.iloc[i - 1] > cd):
            ax.hlines(bar_y, rs.iloc[i] - .03, rs.iloc[j] + .03, color="k", lw=2.5); bar_y += .15
    sig = o3[o3.nemenyi_sig].pair.tolist()
    ax.set_title(f"Critical-difference diagram (Friedman+Nemenyi, n={N} images)"
                 + (" — no pair exceeds CD" if not sig else " — exceeds CD: " + ", ".join(sig)), fontsize=9)
    psave(fig, "fig10_critical_difference")

    # Figure 11: residual per-image Dice vs covariates (three panels, as in the paper)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for a_, c, lbl in zip(ax, covs, ["lung area fraction", "mean lung HU", "|z_norm − 0.5| (within patient)"]):
        a_.scatter(img[c], img.dice, s=9, alpha=.5)
        bm = img.groupby(pd.qcut(img[c], 6), observed=True).agg(x=(c, "mean"), y=("dice", "mean"))
        a_.plot(bm.x, bm.y, "r-o", ms=3); a_.set(xlabel=lbl)
    ax[0].set_ylabel("per-image Dice")
    fig.suptitle("Residual per-image error vs image covariates (red = binned mean)", fontsize=9)
    psave(fig, "fig11_failure_modes")

    # Figure 12: qualitative (from section F)
    import shutil
    for ext in ("pdf", "png"):
        if os.path.exists(os.path.join(FIG, f"covid_fig_qualitative.{ext}")):
            shutil.copy(os.path.join(FIG, f"covid_fig_qualitative.{ext}"), os.path.join(PF, f"fig12_qualitative.{ext}"))

    # Figure 13: split sensitivity (random vs Z-blocked as in the paper, plus leave-one-patient-out)
    sc_col = {"random_slice": "#4c72b0", "z_blocked": "#dd8452", "patient_lopo": "#55a868"}
    sc_lab = {"random_slice": "random_slice (6 seeds)", "z_blocked": "z_blocked (6 seeds)", "patient_lopo": "patient_lopo (10 folds)"}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for j, a in enumerate(["unet", "resunetpp"]):
        for i, sch in enumerate(["random_slice", "z_blocked", "patient_lopo"]):
            v = lp[(lp.arch == a) & (lp.scheme == sch)].heldout_dice.values
            x = j * 3.6 + i
            ax.scatter(np.full(v.size, x) + RNG.uniform(-.1, .1, v.size), v, s=16, alpha=.8,
                       color=sc_col[sch], label=sc_lab[sch] if j == 0 else None)
            ax.hlines(v.mean(), x - .25, x + .25, color="k", lw=2)
    ax.set_xticks([1, 4.6]); ax.set_xticklabels(["unet", "resunetpp"])
    ax.set(ylabel="held-out Dice @thr", title="Split sensitivity: random vs Z-blocked vs patient-level")
    ax.legend(fontsize=7)
    psave(fig, "fig13_split_sensitivity")
    print("article figures written to", os.path.relpath(PF, BASE))




    with open(f"{TAB}/phase7_covid_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(_lines) + "\n")
    P("\n" + "="*78); P("wrote phase7_covid_report.txt + phase7_covid_*.csv")
    print(f"tables: {TAB}\nfigures: {PF}")
    return 0


# =============================================================================
# 10. MAIN
# =============================================================================
def main():
    start = session_start()
    banner("LUNG CT STABILITY STUDY -- all experiments")
    setup_workspace()
    check_packages()
    n_ok = check_gpus()
    write_state(sessions=read_state().get("sessions", []) + [time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start))])
    log(f"output folder: {OUT}\nCT data from : {data_dir()}")

    banner("STEP 2  data")
    prepare_data()
    if not (TABLES / "near_duplicates.csv").exists():
        banner("STEP 3  near-duplicate check")
        try:
            near_duplicate_check()
        except Exception as e:                           # informational only
            log(f"(near-duplicate check failed: {e})")

    banner("STEPS 4-9  training")
    if n_ok == 0 and DEVICE == "cuda":
        raise SystemExit("no usable CUDA GPU found -- the experiments need an NVIDIA GPU")
    stages = list(STAGES) if RUN_STAGES == "all" else [s.strip() for s in RUN_STAGES.split(",")]
    rc = train_parallel(stages, GPUS or max(1, n_ok), BUDGET_HOURS)

    if rc == 0 and RUN_ANALYSIS:
        run_analysis()
    banner("STEP 11  results bundle")
    write_state()
    package()
    if rc == 0:
        log("\nALL DONE. Report: " + str(TABLES / "phase7_covid_report.txt") + "\nFigures: " + str(FIGS_PAPER))
    elif rc == 3:
        log("\nTraining not finished within the time budget (finished runs are saved).\n"
            "Run the same command again to continue; finished runs are skipped.")
    else:
        log(f"\n!! training failed -- see {LOGS}")
    return rc


if __name__ == "__main__":
    main()
