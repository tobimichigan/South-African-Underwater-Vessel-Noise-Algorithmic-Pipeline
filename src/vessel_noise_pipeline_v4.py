#!/usr/bin/env python3
"""
South African underwater vessel-noise pipeline, version 4 (single file, Colab or CLI).

v4 changes: separate CPU and GPU settings chosen automatically, a CNN time limit,
early stopping for boosted trees and CNN, best model saved by validation score,
resumable checkpoints mirrored to Drive, GPU-to-CPU fallback, faster features.

v3 changes: passage references are split by vessel identity (MMSI or hull_id from the
VTUAD registry, checked against the class folder), reference reading is resumable and
stops cleanly if Google Drive disconnects, and far fewer Drive operations are made.

v2 changes: manifest-aware leakage-safe reference grouping, reference cache,
station-balanced backgrounds, training-only augmentation, fresh mixtures every CNN
epoch, an energy-weighted per-cell CNN that mirrors the target definition, seed
ensembling, and domain-shift diagnostics. Scores are NOT comparable with v1.

Target : share_added_vessel = sum(E_added) / sum(E_mixture) over observed
         minute-band cells, with E = 10**(dB/10).  Score = 1 - RMSE.

Usage
  Colab : drive.mount('/content/drive'); then  !python vessel_noise_pipeline.py
  Check : python vessel_noise_pipeline.py --smoke-test      (mock data, no Drive)
  Infer : python vessel_noise_pipeline.py --mode infer      (reuse saved models)

Units, time alignment and missing data (reproducibility notes)
  * Levels are treated as dB in the export convention (not verified as absolute
    pressure). All adding/averaging is done in linear energy, never in dB.
  * Windows are 15 one-minute slots aligned to quarter hours of the export clock
    `t`. No time-zone conversion is applied.
  * Blank / NaN means "not observed", never silence. Minutes with dur < MIN_DUR_S
    are treated as unobserved.
  * External audio is converted to base-10 third-octave mean-square power per
    minute. Its absolute scale is irrelevant: additions are rescaled to a chosen
    energy share before mixing.
"""
from __future__ import annotations

import argparse, gc, hashlib, json, logging, os, platform, random, re, shutil, sys
import tempfile, time, warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import matplotlib

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")                      # safe backend for headless runs
import matplotlib.pyplot as plt
import joblib
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.optimize import nnls
from tqdm.auto import tqdm

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None
try:
    import soundfile as sf
except ImportError:
    sf = None
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="Mean of empty slice")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stdout, force=True)
log = logging.getLogger("vessel")

N_MIN, N_BAND = 15, 25
BANDS_HZ = 1000.0 * 10.0 ** (np.arange(-15, 10) / 10.0)       # 31.6 Hz .. 7.94 kHz
SPLIT_FRACS = {"train": 0.40, "val": 0.15, "test": 0.15, "holdout": 0.30}


# ----------------------------------------------------------------- configuration
@dataclass
class Config:
    root_path: str = "/content/drive/MyDrive/UNDERWATER_ACOUSTIC_DATA"
    sa_dir_name: str = "SouthAfrica_Real AcousticsFiles"
    out_dir: str = ""                       # default: local disk in Colab, else <root>/vessel_outputs_v4
    external_dirs: list = field(default_factory=lambda: [
        "marine_acoustic_data/onc_zenodo", "onc_zenodo"])
    ais_csv: str = ""                       # optional: columns t,lat,lon,mmsi
    ais_utc_offset_hours: float | None = None   # export clock minus AIS UTC

    seed: int = 42
    mode: str = "train"                     # train | infer
    chunk_rows: int = 10_000
    max_chunks_per_file: int | None = None  # None = use all data
    memory_limit_pct: float = 88.0
    min_dur_s: float = 30.0
    min_obs_minutes: int = 8
    quality_bad_values: dict = field(default_factory=dict)  # {"flag_col": bad_value}

    n_synthetic: int = 60_000               # evaluation + monitoring mixtures (40/15/15/30)
    n_train_aug: int = 80_000               # extra augmented TRAIN-source mixtures (trees)
    station_balance: float = 0.5            # 0 = by window count, 1 = all stations equal
    augment_prob: float = 0.6               # training mixtures only
    match_test_bands: bool = False          # copy Test.csv missingness; check rules first
    p_zero: float = 0.30                    # share of windows with no addition
    share_max: float = 0.95
    share_beta: tuple = (1.0, 2.0)          # shape of positive shares (assumption)
    max_external_files: int = 3000
    ref_balance: float = 0.5                # 0 = by clip count, 1 = every vessel equal
    require_vessel_ids: bool = True         # stop if clips cannot be tied to a vessel
    local_cache_dir: str = ""               # default: ~/.vessel_cache
    full_inventory: bool = False            # listing 60k Drive files is slow and fragile
    max_audio_minutes_per_file: int = 15
    reference_group_regex: str = r"[_\-]?(seg|chunk|part)?[_\-]?\d{1,4}$"

    n_search: int = 6                       # random-search draws (no AutoML)
    cv_folds: int = 5
    use_cnn: bool = True
    ssl_epochs: int = 3
    epochs: int = 60
    patience: int = 8                       # epochs without improvement
    samples_per_epoch: int = 40_000         # drawn fresh every epoch
    cnn_seeds: int = 3
    width: int = 48
    cell_loss: float = 0.5
    min_delta: float = 3e-4                 # smallest RMSE gain that counts
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 0.02
    dropout: float = 0.15
    gpu_mem_gb: float = 2.0
    device: str = "auto"                    # auto | cpu | cuda
    cnn_max_minutes: float = 90.0           # time limit for the CNN stage; 0 = none
    resume: bool = True                     # continue from checkpoints after a stop
    backup_dir: str = ""                    # default: <root>/vessel_backup_v4
    tune_rows: int = 20_000
    loso_iter: int = 200

    map_windows_per_station: int = 3000
    n_cases_per_station: int = 1
    show_plots: bool = True
    smoke_test: bool = False


# Settings that differ on a CPU runtime. Anything you set yourself is never overridden.
CPU_PROFILE = dict(n_synthetic=30_000, n_train_aug=30_000, n_search=3, cv_folds=3,
                   tune_rows=12_000, loso_iter=100, epochs=40, patience=6,
                   samples_per_epoch=10_000, cnn_seeds=2, width=24, batch_size=128,
                   ssl_epochs=1, map_windows_per_station=1000)


def resolve_device(cfg) -> str:
    gpu = torch is not None and torch.cuda.is_available()
    if cfg.device == "cuda" and not gpu:
        log.warning("GPU requested but not available: using CPU")
    return "cuda" if gpu and cfg.device in ("auto", "cuda") else "cpu"


def apply_profile(cfg, explicit: set) -> None:
    cfg.device = resolve_device(cfg)
    if cfg.device == "cpu":
        for k, v in CPU_PROFILE.items():
            if k not in explicit:
                setattr(cfg, k, v)
        if torch is not None:
            torch.set_num_threads(os.cpu_count() or 1)
    log.info("DEVICE %s | width %d, %d samples/epoch, up to %d epochs, patience %d, "
             "%d seed(s), CNN limit %s min", cfg.device.upper(), cfg.width,
             cfg.samples_per_epoch, cfg.epochs, cfg.patience, cfg.cnn_seeds,
             cfg.cnn_max_minutes or "none")


class Store:
    """Atomic saves in the output folder, mirrored to a backup folder (Drive)."""

    def __init__(self, out: Path, backup: Path | None):
        self.out, self.backup = out, backup

    def save(self, rel: str, writer) -> None:
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        writer(part)
        os.replace(part, path)
        if self.backup is not None:
            try:
                target = self.backup / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target.with_name(target.name + ".part"))
                os.replace(target.with_name(target.name + ".part"), target)
            except OSError as exc:
                log.warning("backup of %s failed (training continues): %s", rel, exc)

    def find(self, rel: str) -> Path | None:
        """Local copy if present, otherwise restore it from the backup."""
        path = self.out / rel
        if path.exists():
            return path
        try:
            if self.backup is not None and (self.backup / rel).exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.backup / rel, path)
                return path
        except OSError as exc:
            log.warning("could not restore %s: %s", rel, exc)
        return None


def fingerprint(*parts) -> str:
    h = hashlib.md5()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()


# ------------------------------------------------------------- memory and utils
def mem_pct() -> float:
    return psutil.virtual_memory().percent


def force_cleanup(tag: str = "") -> None:
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    rss = psutil.Process().memory_info().rss / 1e9
    log.info("[mem] %-26s rss=%.2f GB system=%.0f%%", tag, rss, mem_pct())


def memory_ok(cfg: Config) -> bool:
    if mem_pct() < cfg.memory_limit_pct:
        return True
    gc.collect()
    return mem_pct() < cfg.memory_limit_pct


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def stable_hash(text: str) -> int:
    return int(hashlib.sha1(text.encode()).hexdigest()[:12], 16)


class Plotter:
    """Every figure is saved with plt.savefig, then shown with plt.show."""

    def __init__(self, out: Path, show: bool):
        self.dir = out / "plots"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.show = show

    def done(self, name: str) -> None:
        plt.tight_layout()
        plt.savefig(self.dir / f"{name}.png", dpi=200, bbox_inches="tight")
        if self.show and matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close("all")


# ------------------------------------------------------------------- discovery
def walk_files(base: Path):
    """os.walk that never enters feature-array or output folders (tens of thousands of files)."""
    for folder, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if not d.startswith("vessel_")
                         and "features" not in d.lower())
        for name in sorted(files):
            yield Path(folder) / name


def find_file(root: Path, names: list[str], preferred: Path | None = None) -> Path | None:
    if preferred is not None and preferred.exists():
        return preferred
    wanted = {n.lower().replace("_", "") for n in names}
    hits = [p for p in walk_files(root) if p.name.lower().replace("_", "") in wanted]
    return sorted(hits, key=lambda p: (len(p.parts), str(p)))[0] if hits else None


def inventory(root: Path, out: Path) -> pd.DataFrame:
    rows = []
    for p in tqdm(sorted(root.rglob("*")), desc="inventory"):
        if p.is_file() and not any(x.startswith("vessel_") for x in p.relative_to(root).parts):
            rows.append((str(p.relative_to(root)), p.suffix.lower(), p.stat().st_size))
    df = pd.DataFrame(rows, columns=["path", "ext", "bytes"])
    df.to_csv(out / "file_inventory.csv", index=False)
    if len(df):
        log.info("files by type:\n%s", df.groupby("ext")["bytes"].agg(["count", "sum"]).to_string())
    return df


def band_columns(columns) -> dict[int, str]:
    """Map band index -> column name, for names such as TOL_31.6 or TOL_8000."""
    found: dict[int, tuple[float, str]] = {}
    for c in columns:
        m = re.fullmatch(r"(?:.*?tol[_ ]?)(\d+(?:[._p]\d+)?)(?:\s*hz)?", str(c).strip(), re.I)
        if not m:
            continue
        hz = float(m.group(1).replace("_", ".").replace("p", "."))
        i = int(np.argmin(np.abs(np.log10(BANDS_HZ) - np.log10(max(hz, 1e-3)))))
        err = abs(np.log10(hz / BANDS_HZ[i])) if hz > 0 else 9
        if err < 0.03 and (i not in found or err < found[i][0]):
            found[i] = (err, c)
    return {i: c for i, (_, c) in found.items()}


# ----------------------------------------------------- South African background
def iter_table(path: Path, columns: list[str] | None, chunk_rows: int):
    if path.suffix.lower() == ".parquet":
        if pq is None:
            raise ImportError("pip install pyarrow")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=chunk_rows, columns=columns):
            yield batch.to_pandas()
    else:
        yield from pd.read_csv(path, chunksize=chunk_rows, usecols=columns)


def table_columns(path: Path) -> list[str]:
    if path.suffix.lower() == ".parquet":
        return list(pq.ParquetFile(path).schema.names)
    return list(pd.read_csv(path, nrows=0).columns)


def load_station(path: Path, cfg: Config):
    """Return (windows_dB [n,15,25] float32, metadata) for one site file."""
    cols = table_columns(path)
    bmap = band_columns(cols)
    tcol = next((c for c in cols if c.lower() in ("t", "timestamp", "time", "datetime")), None)
    if tcol is None or len(bmap) < 5:
        log.warning("skip %s: time column=%s, band columns=%d", path.name, tcol, len(bmap))
        return None
    dcol = next((c for c in cols if c.lower() == "dur"), None)
    scol = next((c for c in cols if c.lower() in ("station", "station_id", "site", "site_id")), None)
    rcol = next((c for c in cols if c.lower() in ("recorder", "recorder_id")), None)
    flags = [c for c in cols if re.search(r"flag|quality|clip|valid", c, re.I)]
    if flags:
        log.info("%s quality columns %s (applied: %s)", path.name, flags,
                 cfg.quality_bad_values or "none; set quality_bad_values after reading DATA_DICTIONARY.md")
    use = [c for c in [tcol, dcol, scol, rcol, *bmap.values()] if c]
    use += [c for c in cfg.quality_bad_values if c in cols and c not in use]

    parts = []
    for k, chunk in enumerate(iter_table(path, use, cfg.chunk_rows)):
        if cfg.max_chunks_per_file and k >= cfg.max_chunks_per_file:
            break
        if not memory_ok(cfg):
            log.warning("memory limit reached; %s truncated at chunk %d", path.name, k)
            break
        try:
            lv = np.full((len(chunk), N_BAND), np.nan, np.float32)
            for i, c in bmap.items():
                lv[:, i] = pd.to_numeric(chunk[c], errors="coerce").to_numpy(np.float32)
            lv[~np.isfinite(lv)] = np.nan
            if dcol:
                lv[pd.to_numeric(chunk[dcol], errors="coerce").to_numpy() < cfg.min_dur_s] = np.nan
            for c, bad in cfg.quality_bad_values.items():
                if c in chunk:
                    lv[(chunk[c] == bad).to_numpy()] = np.nan
            t = pd.to_datetime(chunk[tcol], errors="coerce")
            if getattr(t.dt, "tz", None) is not None:
                t = t.dt.tz_localize(None)
            meta = pd.DataFrame({
                "t": t.to_numpy(),
                "station": chunk[scol].astype(str).to_numpy() if scol else path.stem,
                "recorder": chunk[rcol].astype(str).to_numpy() if rcol else "r0"})
            keep = meta["t"].notna().to_numpy()
            parts.append((meta[keep], lv[keep]))
        except Exception as exc:                     # one bad chunk must not stop the run
            log.error("chunk %d of %s failed: %s", k, path.name, exc)
    if not parts:
        return None
    meta = pd.concat([m for m, _ in parts], ignore_index=True)
    lv = np.concatenate([v for _, v in parts])
    del parts

    t = pd.DatetimeIndex(meta["t"])
    meta["t0"] = t.floor("15min")
    meta["slot"] = ((t - pd.DatetimeIndex(meta["t0"])).total_seconds() // 60).astype(int)
    groups = meta.groupby(["station", "recorder", "t0"], sort=True)
    gid = groups.ngroup().to_numpy()
    win = np.full((groups.ngroups, N_MIN, N_BAND), np.nan, np.float32)
    win[gid, meta["slot"].to_numpy()] = lv
    info = groups.size().reset_index()[["station", "recorder", "t0"]]
    ok = np.isfinite(win).any(axis=2).sum(axis=1) >= cfg.min_obs_minutes
    return win[ok], info[ok].reset_index(drop=True)


def load_backgrounds(cfg: Config, root: Path):
    sa = root / cfg.sa_dir_name / "acoustics"
    files = sorted(sa.glob("*.parquet")) if sa.exists() else []
    if not files:
        files = sorted(p for p in root.rglob("*.parquet") if p.parent.name.lower() == "acoustics")
    if not files:
        raise FileNotFoundError(f"No acoustics/*.parquet found under {root}")
    wins, infos = [], []
    for f in tqdm(files, desc="SA stations"):
        res = load_station(f, cfg)
        if res is not None:
            wins.append(res[0])
            infos.append(res[1])
        force_cleanup(f.stem)
    bg = np.concatenate(wins)
    info = pd.concat(infos, ignore_index=True)
    # Leakage unit: station x ISO week. A whole block goes to exactly one split.
    iso = pd.DatetimeIndex(info["t0"]).isocalendar()
    info["block"] = (info["station"] + "|" + iso["year"].astype(str).to_numpy()
                     + "-W" + iso["week"].astype(str).to_numpy())
    log.info("background windows: %d from %d stations, %d blocks",
             len(bg), info["station"].nunique(), info["block"].nunique())
    return bg, info


def load_test(path: Path):
    df = pd.read_csv(path)
    ids = df["ID"].astype(str).to_numpy()
    x = np.full((len(df), N_MIN, N_BAND), np.nan, np.float32)
    n_cols = 0
    for c in df.columns:
        m = re.fullmatch(r"m(\d+)_TOL_([\d.]+)", c)
        if m:
            j = int(np.argmin(np.abs(np.log10(BANDS_HZ) - np.log10(float(m.group(2))))))
            x[:, int(m.group(1)) - 1, j] = pd.to_numeric(df[c], errors="coerce")
            n_cols += 1
    if n_cols != N_MIN * N_BAND:
        raise ValueError(f"Test file has {n_cols} acoustic columns, expected {N_MIN * N_BAND}")
    return ids, x


# ------------------------------------------------------ external passage refs
def audio_to_minutes(path: Path, max_minutes: int) -> np.ndarray | None:
    """Audio -> [minutes, 25] linear mean-square power per third-octave band."""
    with sf.SoundFile(path) as fh:
        sr = fh.samplerate
        n = int(sr)                                   # 1 s frames, 1 Hz resolution
        win = np.hanning(n).astype(np.float32)
        freqs = np.fft.rfftfreq(n, 1 / sr)
        lo, hi = BANDS_HZ * 10 ** -0.05, BANDS_HZ * 10 ** 0.05
        masks = [(freqs >= a) & (freqs < b) for a, b in zip(lo, hi)]
        frames = []
        for block in fh.blocks(blocksize=n, dtype="float32", always_2d=True):
            if len(block) < n // 2 or len(frames) >= 60 * max_minutes:
                break
            x = np.zeros(n, np.float32)
            x[: len(block)] = block[:, 0]
            p = np.abs(np.fft.rfft((x - x.mean()) * win)) ** 2 * 2 / (n * np.sum(win ** 2))
            frames.append([p[m].sum() if m.any() and h <= sr / 2 else np.nan
                           for m, h in zip(masks, hi)])
    if not frames:
        return None
    fr = np.asarray(frames, np.float32)
    return np.stack([np.nanmean(fr[i:i + 60], axis=0) for i in range(0, len(fr), 60)])


def table_to_minutes(path: Path, cfg: Config) -> list[tuple[str, np.ndarray]]:
    """Feature tables with TOL_* columns in dB. Other layouts are logged and skipped."""
    cols = table_columns(path)
    bmap = band_columns(cols)
    if len(bmap) < 10:
        return []
    idc = next((c for c in cols if c.lower() in
                ("recording_id", "file", "filename", "clip_id", "mmsi", "vessel_id")), None)
    store: dict[str, list] = {}
    for k, chunk in enumerate(iter_table(path, None, cfg.chunk_rows)):
        if k >= 3 or not memory_ok(cfg):
            log.warning("%s truncated after %d chunks", path.name, k)
            break
        e = np.full((len(chunk), N_BAND), np.nan, np.float32)
        for i, c in bmap.items():
            e[:, i] = 10 ** (pd.to_numeric(chunk[c], errors="coerce").to_numpy(np.float32) / 10)
        keys = chunk[idc].astype(str).to_numpy() if idc else np.array([path.stem] * len(chunk))
        for key in pd.unique(keys):
            store.setdefault(str(key), []).append(e[keys == key])
    return [(f"{path.stem}:{k}", np.concatenate(v)[: cfg.max_audio_minutes_per_file])
            for k, v in store.items()]


BACKGROUND_RE = re.compile(r"background|ambient|no[_ -]?(vessel|ship)", re.I)
STAMP_RE = re.compile(r"^(.*?)[_-]?((?:19|20)\d{6})[T_-]?\d{4,6}")
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".aif", ".aiff"}


def load_registry(cfg: Config, root: Path) -> dict:
    """VTUAD clip number -> (vessel group, class label), vessel clips only.

    metadata.csv lists path './vessel/<n>.wav' with MMSI; registry_anonymized.csv
    lists the same with hull_id. One identifier type is used for the whole run, so
    a vessel can never appear under two names."""
    for filename, idcol in (("metadata.csv", "MMSI"), ("registry_anonymized.csv", "hull_id")):
        table: dict = {}
        for d in cfg.external_dirs:
            base = root / d
            if not base.exists():
                continue
            for path in (p for p in walk_files(base) if p.name == filename):
                df = pd.read_csv(path, dtype=str)
                if not {"path", "label", idcol} <= set(df.columns):
                    continue
                for r in df.dropna(subset=["path", idcol]).itertuples(index=False):
                    parts = Path(r.path).parts
                    if len(parts) >= 2 and parts[-2] == "vessel":
                        ident = str(getattr(r, idcol)).removesuffix(".0")
                        table[Path(r.path).stem] = (f"hull/{ident}", str(r.label).lower())
        if table:
            log.info("vessel registry: %s, %d clips, %d vessels", filename, len(table),
                     len({g for g, _ in table.values()}))
            return table
    return {}


def source_group(name: str, folder: str, cfg: Config) -> str:
    """Fallback for audio outside the registry: recorder+date, else trimmed file stem."""
    m = STAMP_RE.match(name)
    if m:
        return f"day/{m.group(1)}/{m.group(2)}"
    stem = re.sub(cfg.reference_group_regex, "", name, flags=re.I) or name
    return f"{folder}/{stem}"


def list_reference_files(cfg: Config, root: Path) -> list[Path]:
    """Vessel audio (and TOL tables), duplicates removed BEFORE anything is read."""
    files, seen, n_background, n_copy = [], set(), 0, 0
    for d in cfg.external_dirs:
        base = root / d
        if not base.exists():
            continue
        for f in walk_files(base):
            ext = f.suffix.lower()
            if ext not in AUDIO_EXTS | {".csv", ".parquet"}:
                continue
            if BACKGROUND_RE.search(str(f.relative_to(root))):
                n_background += 1
                continue
            if ext not in AUDIO_EXTS and len(band_columns(table_columns(f))) < 10:
                continue
            key = (f.parent.name, f.name, f.stat().st_size)
            if key in seen:
                n_copy += 1
                continue
            seen.add(key)
            files.append(f)
    log.info("reference files %d (skipped %d background, %d copies)",
             len(files), n_background, n_copy)
    random.Random(cfg.seed).shuffle(files)
    return files[: cfg.max_external_files]


def drive_alive(root: Path) -> bool:
    try:
        os.stat(root)
        next(os.scandir(root), None)
        return True
    except OSError:
        return False


def read_one(f: Path, cfg: Config) -> list[tuple[str, np.ndarray]]:
    """Copy audio to local disk first, so decoding never depends on the Drive mount."""
    if f.suffix.lower() not in AUDIO_EXTS:
        return table_to_minutes(f, cfg)
    if sf is None:
        raise ImportError("pip install soundfile")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / f.name
        shutil.copyfile(f, local)
        m = audio_to_minutes(local, cfg.max_audio_minutes_per_file)
    return [] if m is None else [(f.stem, m)]


def read_reference_files(cfg: Config, root: Path, files: list[Path]) -> dict:
    """Resumable: progress is saved locally every 20 files and mirrored to Drive."""
    name = f"refs_v3_{cfg.max_audio_minutes_per_file}min.joblib"
    local = Path(cfg.local_cache_dir or Path.home() / ".vessel_cache") / name
    remote = root / "vessel_cache" / name
    cache: dict = {}
    for path in (remote, local):
        try:
            if path.exists():
                cache.update(joblib.load(path))
        except Exception as exc:
            log.warning("ignoring unreadable cache %s: %s", path, exc)

    def save() -> None:
        for path in (local, remote):
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".part")
                joblib.dump(cache, part, compress=3)
                os.replace(part, path)
            except OSError as exc:
                log.warning("could not write cache %s: %s", path, exc)

    keys = {f: f"{f.parent.name}/{f.name}:{f.stat().st_size}" for f in files}
    todo = [f for f in files if keys[f] not in cache]
    log.info("references already cached: %d, to read: %d", len(files) - len(todo), len(todo))
    failed, streak = [], 0
    for n, f in enumerate(tqdm(todo, desc="external refs"), 1):
        if not memory_ok(cfg):
            save()
            raise RuntimeError("Memory limit while reading references. Restart and rerun.")
        for attempt in range(3):
            try:
                cache[keys[f]] = read_one(f, cfg)
                streak = 0
                break
            except ImportError:
                raise
            except Exception as exc:
                error = repr(exc)[:200]
                if not drive_alive(root):
                    attempt = 2
                    streak = 99
                    break
                time.sleep(2 * (attempt + 1))
        else:
            failed.append(f"{f.name}: {error}")
            streak += 1
        if streak >= 5:
            save()
            raise RuntimeError(
                f"Reading stopped after {len(cache)} files: Google Drive looks disconnected. "
                "Run drive.mount('/content/drive', force_remount=True), then run again; "
                "finished files are not re-read.")
        if n % 20 == 0:
            save()
    if todo:
        save()
    if failed:
        log.warning("%d files failed (first 3: %s)", len(failed), failed[:3])
    if len(failed) > 0.05 * len(files):
        raise RuntimeError(f"{len(failed)} of {len(files)} reference files failed; fix before training.")
    return {f: cache[keys[f]] for f in files if keys[f] in cache}


def load_references(cfg: Config, root: Path):
    """Return (list of [m,25] linear energy, vessel group labels, provenance string)."""
    registry = load_registry(cfg, root)
    files = list_reference_files(cfg, root)

    # Check the clip-number mapping against the class folder BEFORE the slow read.
    vt = [f for f in files if f.parent.name.startswith("vtuad_wav_")]
    matched = [f for f in vt if f.stem in registry]
    agree = [f for f in matched if f.parent.name[len("vtuad_wav_"):].lower()
             == registry[f.stem][1].replace(" ", "").replace("_", "")]
    log.info("registry match %d/%d clips, class folder agrees for %d",
             len(matched), len(vt), len(agree))
    if cfg.require_vessel_ids and vt and (len(matched) < 0.95 * len(vt)
                                          or len(agree) < 0.98 * len(matched)):
        raise RuntimeError("Clips cannot be reliably tied to vessels (see the log line above). "
                           "Splitting would risk leakage. Check metadata.csv.")

    data = read_reference_files(cfg, root, files)
    refs, groups, seen = [], [], set()
    for f, items in data.items():
        for name, m in items:
            if np.isfinite(m).any(axis=0).sum() < 15 or not np.nansum(m) > 0:
                continue
            digest = hashlib.md5(np.nan_to_num(m).tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            known = f.parent.name.startswith("vtuad_wav_") and f.stem in registry
            if not known and cfg.require_vessel_ids and registry:
                log.warning("left out %s: no vessel identity", f.name)
                continue
            refs.append(m)
            groups.append(registry[f.stem][0] if known
                          else source_group(name, f.parent.name, cfg))
    log.info("references %d from %d vessels or source groups", len(refs), len(set(groups)))
    if len(set(groups)) < 8:
        raise RuntimeError(f"Only {len(set(groups))} independent sources; need at least 8.")
    return refs, groups, "external recordings, split by vessel" if registry else "external recordings"


# ------------------------------------------------------------ splits, synthesis
def group_split(groups: np.ndarray, seed: int) -> np.ndarray:
    """Assign whole groups to train/val/test/holdout close to 40/15/15/30 by count."""
    counts = pd.Series(groups).value_counts()
    order = sorted(counts.index, key=lambda g: stable_hash(f"{seed}|{g}"))
    total, filled = counts.sum(), {k: 0 for k in SPLIT_FRACS}
    assign = {}
    for g in order:
        k = max(SPLIT_FRACS, key=lambda s: SPLIT_FRACS[s] - filled[s] / total)
        assign[g] = k
        filled[k] += counts[g]
    return np.array([assign[g] for g in groups])


def fit_reference(ref: np.ndarray, rng) -> np.ndarray:
    """Place one passage reference inside a 15-minute window (assumed construction)."""
    if len(ref) == 1:                                   # short clip -> transit envelope
        dur = int(rng.integers(1, 8))
        env = 1 / (1 + ((np.arange(dur) - (dur - 1) / 2) / rng.uniform(0.7, 2.5)) ** 2)
        ref = env[:, None] * ref
    out = np.zeros((N_MIN, N_BAND), np.float32)
    start = int(rng.integers(-(len(ref) // 2), N_MIN - len(ref) // 2))
    a, b = max(start, 0), min(start + len(ref), N_MIN)
    out[a:b] = np.nan_to_num(ref[a - start: b - start])
    return out


def mix_window(bg_db: np.ndarray, ref: np.ndarray, share: float, cells: bool = False):
    """Add `ref` to a background so that the added energy fraction equals `share`."""
    obs = np.isfinite(bg_db)
    eb = np.where(obs, 10 ** (np.nan_to_num(bg_db) / 10.0), 0.0).astype(np.float64)
    er = np.where(obs, ref, 0.0).astype(np.float64)
    if share <= 0 or er.sum() <= 0:
        out = (bg_db.copy(), 0.0)
        return (*out, np.zeros_like(bg_db)) if cells else out
    er *= share / (1 - share) * eb.sum() / er.sum()
    mix = eb + er
    db = np.where(obs, 10 * np.log10(np.maximum(mix, 1e-30)), np.nan).astype(np.float32)
    out = (db, float(er.sum() / mix.sum()))
    return (*out, (er / np.maximum(mix, 1e-30)).astype(np.float32)) if cells else out


def smooth_response(rng, sd: float) -> np.ndarray:
    """Smooth random per-band gain in dB (recorder / propagation variation)."""
    return np.interp(np.arange(N_BAND), np.linspace(0, N_BAND - 1, 5), rng.normal(0, sd, 5))


class Mixer:
    """Draws mixtures from the sources of ONE split only."""

    def __init__(self, bg, info, refs, bg_idx, ref_idx, cfg: Config, masks=None,
                 ref_groups=None):
        self.bg, self.refs, self.cfg, self.masks = bg, refs, cfg, masks
        self.bg_idx, self.ref_idx = bg_idx, ref_idx
        st = info["station"].to_numpy()[bg_idx]
        counts = pd.Series(st).value_counts()
        w = counts[st].to_numpy() ** (-cfg.station_balance)
        self.p = w / w.sum()
        g = np.asarray(ref_groups)[ref_idx] if ref_groups is not None else ref_idx
        per = pd.Series(g).value_counts()
        wr = per[g].to_numpy() ** (-cfg.ref_balance)
        self.pr = wr / wr.sum()

    def draw(self, n: int, rng, augment: bool = False):
        cfg = self.cfg
        X = np.empty((n, N_MIN, N_BAND), np.float32)
        C = np.zeros((n, N_MIN, N_BAND), np.float32)
        y = np.zeros(n, np.float32)
        b = rng.choice(self.bg_idx, n, p=self.p)
        r = rng.choice(self.ref_idx, n, p=self.pr)
        for k in range(n):
            back = self.bg[b[k]]
            ref = fit_reference(self.refs[r[k]], rng)
            if augment and rng.random() < cfg.augment_prob:
                back = (back + smooth_response(rng, 1.5)).astype(np.float32)
                ref = ref * 10 ** (smooth_response(rng, 3.0) / 10)
                if rng.random() < 0.2:                 # two passages in one window
                    other = fit_reference(self.refs[rng.choice(self.ref_idx, p=self.pr)], rng)
                    ref = ref + other * (ref.sum() / max(other.sum(), 1e-30)) * rng.uniform(0.2, 1)
            if self.masks is not None and rng.random() < 0.5:
                back = np.where(self.masks[rng.integers(len(self.masks))], back, np.nan)
                if not np.isfinite(back).any():
                    back = self.bg[b[k]]
            s = 0.0 if rng.random() < cfg.p_zero else min(
                cfg.share_max, rng.beta(*cfg.share_beta) * cfg.share_max)
            X[k], y[k], C[k] = mix_window(back, ref, s, cells=True)
        return X, y, C, b, r


def synthesise(bg, info, refs, ref_groups, cfg: Config, masks=None):
    """Fixed, un-augmented sets for each split, plus augmented training mixtures."""
    bg_split = group_split(info["block"].to_numpy(), cfg.seed)
    ref_split = group_split(np.array(ref_groups), cfg.seed + 1)
    mixers = {}
    for name in SPLIT_FRACS:
        bi, ri = np.flatnonzero(bg_split == name), np.flatnonzero(ref_split == name)
        if not len(bi) or not len(ri):
            raise RuntimeError(f"Split '{name}' is empty; need more blocks or reference groups.")
        mixers[name] = Mixer(bg, info, refs, bi, ri, cfg, masks, ref_groups)
        log.info("%-8s backgrounds %d, references %d", name, len(bi), len(ri))

    def build(name, n, augment, tag):
        rng = np.random.default_rng(stable_hash(f"{cfg.seed}|{tag}"))
        X, y, _, b, r = mixers[name].draw(n, rng, augment)
        meta = pd.DataFrame({"split": name, "bg_index": b, "ref_index": r,
                             "station": info["station"].to_numpy()[b],
                             "block": info["block"].to_numpy()[b],
                             "ref_group": np.array(ref_groups)[r]})
        return X, y, meta

    parts = [build(k, int(round(cfg.n_synthetic * f)), False, k) for k, f in SPLIT_FRACS.items()]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    meta = pd.concat([p[2] for p in parts], ignore_index=True)
    aug = build("train", cfg.n_train_aug, True, "train-aug")
    return X, y, meta["split"].to_numpy(), meta, bg_split, aug, mixers["train"]


def verify_data_splits(X, meta: pd.DataFrame, out: Path, n_aug: int = 0) -> None:
    """Fail loudly if any background block, reference source or window crosses splits."""
    for col in ("block", "ref_group", "bg_index"):
        n = meta.groupby(col)["split"].nunique()
        if (n > 1).any():
            raise AssertionError(f"LEAK: {int((n > 1).sum())} values of '{col}' span splits")
    h = pd.Series([hashlib.md5(np.nan_to_num(w, nan=-999).round(3).tobytes()).hexdigest()
                   for w in X])
    cross = meta["split"].groupby(h).nunique()
    if (cross > 1).any():
        raise AssertionError("LEAK: identical windows appear in more than one split")
    table = meta["split"].iloc[:len(meta) - n_aug].value_counts(normalize=True).round(3).to_dict()
    (out / "split_report.json").write_text(json.dumps(
        {"fractions": table, "leak_checks": "passed",
         "augmented_train_rows": n_aug,
         "duplicate_windows_within_split": int(h.duplicated().sum())}, indent=2))
    meta.to_csv(out / "split_assignments.csv", index=False)
    log.info("split checks passed: %s", table)


# ------------------------------------------------------------------- features
def featurise(db: np.ndarray, chunk: int = 8000) -> pd.DataFrame:
    parts = []
    for i in range(0, len(db), chunk):
        parts.append(_features(db[i:i + chunk]))
        gc.collect()
    return pd.concat(parts, ignore_index=True)


def nan_quantile(a: np.ndarray, q: float) -> np.ndarray:
    """np.nanpercentile(a, q, axis=1) with linear interpolation, fully vectorised."""
    srt = np.sort(a, axis=1)                              # NaNs sort to the end
    n = np.isfinite(a).sum(axis=1, keepdims=True)
    pos = np.maximum(n - 1, 0) * q / 100.0
    lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    low = np.take_along_axis(srt, lo, axis=1)
    out = low + (np.take_along_axis(srt, hi, axis=1) - low) * (pos - lo)
    return np.where(n > 0, out, np.nan).squeeze(axis=1)


def _features(db: np.ndarray) -> pd.DataFrame:
    n = len(db)
    obs = np.isfinite(db)
    e = np.where(obs, 10 ** (db / 10.0), np.nan).astype(np.float64)
    f: dict[str, np.ndarray] = {}
    total = np.nansum(e, axis=(1, 2))
    f["level_total"] = 10 * np.log10(total / np.maximum(obs.sum(axis=(1, 2)), 1) + 1e-30)
    f["observed_frac"] = obs.mean(axis=(1, 2))
    wmean = np.nanmean(db, axis=(1, 2))
    rel = db - wmean[:, None, None]                         # gain-invariant view
    for name, v in (("mean", np.nanmean(rel, 1)), ("std", np.nanstd(db, 1)),
                    ("max", np.nanmax(rel, 1)), ("min", np.nanmin(rel, 1))):
        for j in range(N_BAND):
            f[f"band_{name}_{BANDS_HZ[j]:.0f}"] = v[:, j]
    # Energy above each band's own floor: a proxy for transient (passing) sources.
    for q in (0, 20, 50):
        floor = nan_quantile(e, q)[:, None, :]
        excess = np.where(obs, np.maximum(e - floor, 0), 0)
        f[f"excess_share_q{q}"] = excess.sum(axis=(1, 2)) / np.maximum(total, 1e-30)
        for lo, hi, tag in ((0, 7, "low"), (7, 15, "mid"), (15, 25, "high")):
            f[f"excess_{tag}_q{q}"] = (excess[:, :, lo:hi].sum((1, 2))
                                       / np.maximum(np.nansum(e[:, :, lo:hi], (1, 2)), 1e-30))
    floor = np.nanmin(e, axis=1, keepdims=True)
    per_band = (np.where(obs, e - floor, 0).sum(1)
                / np.maximum(np.where(obs, e, 0).sum(1), 1e-30))
    for j in range(N_BAND):
        f[f"band_excess_{BANDS_HZ[j]:.0f}"] = per_band[:, j]
    minute = 10 * np.log10(np.nanmean(e, axis=2) + 1e-30)   # broadband per minute
    srt = np.sort(np.where(np.isfinite(minute), minute - wmean[:, None], np.nan), axis=1)
    for k in (0, 3, 7, 11, 14):
        f[f"minute_rank_{k}"] = srt[:, k]
    f["minute_range"] = np.nanmax(minute, 1) - np.nanmin(minute, 1)
    f["minute_peak_median"] = np.nanmax(minute, 1) - nan_quantile(minute, 50)
    f["minute_roughness"] = np.nanmean(np.abs(np.diff(minute, axis=1)), axis=1)
    spec = np.nan_to_num(np.nanmean(e, axis=1))
    p = spec / np.maximum(spec.sum(1, keepdims=True), 1e-30)
    lf = np.log10(BANDS_HZ)
    f["centroid"] = p @ lf
    f["spread"] = np.sqrt(np.maximum(p @ lf ** 2 - f["centroid"] ** 2, 0))
    f["entropy"] = -(p * np.log(p + 1e-12)).sum(1)
    sdb = 10 * np.log10(spec + 1e-30)
    f["slope"] = np.polyfit(lf, sdb.T, 1)[0]
    # Parabolic interpolation: sub-band position of the dominant spectral peak.
    k = np.clip(np.argmax(sdb, axis=1), 1, N_BAND - 2)
    rows = np.arange(n)
    a, b, c = sdb[rows, k - 1], sdb[rows, k], sdb[rows, k + 1]
    den = a - 2 * b + c
    f["peak_pos"] = k + np.clip(np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0), -1, 1)
    co = np.nan_to_num(rel)
    low, high = co[:, :, 3:12].mean(2), co[:, :, 15:].mean(2)
    low -= low.mean(1, keepdims=True)
    high -= high.mean(1, keepdims=True)
    f["low_high_coherence"] = (low * high).sum(1) / (
        np.sqrt((low ** 2).sum(1) * (high ** 2).sum(1)) + 1e-9)
    return pd.DataFrame(f).astype(np.float32).replace([np.inf, -np.inf], np.nan)


def energy_features(F: pd.DataFrame) -> np.ndarray:
    """Received-energy baseline inputs (the write-up asks for this control)."""
    return F[["level_total", "minute_range", "minute_peak_median"]].to_numpy()


# ----------------------------------------------------------------------- metrics
def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def evaluate(y, share, presence) -> dict:
    err = share - y
    present = (y > 0).astype(int)
    hat = (presence >= 0.5).astype(int)
    both = len(np.unique(present)) == 2
    return {
        "n": len(y), "score_1_minus_rmse": 1 - rmse(y, share), "rmse": rmse(y, share),
        "mae": float(np.mean(np.abs(err))), "bias": float(err.mean()),
        "pearson_r": float(np.corrcoef(y, share)[0, 1]) if np.std(share) > 0 else 0.0,
        "r2": float(1 - np.mean(err ** 2) / np.var(y)),
        "snr_db": float(10 * np.log10(np.var(y) / max(np.mean(err ** 2), 1e-12))),
        "within_0.05": float(np.mean(np.abs(err) <= 0.05)),
        "within_0.10": float(np.mean(np.abs(err) <= 0.10)),
        "presence_auc": float(roc_auc_score(present, presence)) if both else np.nan,
        "presence_accuracy": float(accuracy_score(present, hat)),
        "presence_precision": float(precision_score(present, hat, zero_division=0)),
        "presence_recall": float(recall_score(present, hat, zero_division=0)),
        "presence_f1": float(f1_score(present, hat, zero_division=0)),
    }


# ---------------------------------------------------------------------- CNN
def to_images(db: np.ndarray):
    """Channels: relative level, excess over band floor, floor level, band position,
    mask. Also returns the linear-energy weights that define the target."""
    obs = np.isfinite(db)
    e = np.where(obs, 10 ** (np.nan_to_num(db) / 10.0), 0.0).astype(np.float64)
    mean = np.nanmean(db, axis=(1, 2), keepdims=True)
    floor = np.min(np.where(obs, e, np.inf), axis=1, keepdims=True)
    floor = np.where(np.isfinite(floor), floor, 0.0)
    excess = np.where(obs, 1 - floor / np.maximum(e, 1e-30), 0.0)
    rel = np.where(obs, db - mean, 0.0) / 10.0
    floor_rel = np.where(obs, 10 * np.log10(floor + 1e-30) - mean, 0.0) / 10.0
    pos = np.broadcast_to(np.linspace(-1, 1, N_BAND), db.shape)
    img = np.stack([rel, excess, floor_rel, pos, obs], axis=1).astype(np.float32)
    w = (e / np.maximum(e.sum(axis=(1, 2), keepdims=True), 1e-30)).astype(np.float32)
    return img, w


if torch is not None:
    class Block(nn.Module):
        def __init__(self, c, dilation, p):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation), nn.BatchNorm2d(c),
                nn.GELU(), nn.Dropout2d(p), nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))
            self.channel = nn.Sequential(nn.Linear(c, c // 4), nn.GELU(), nn.Linear(c // 4, c))

        def forward(self, x):
            h = self.body(x)
            h = h * torch.sigmoid(self.channel(h.mean((2, 3))))[:, :, None, None]
            return nn.functional.gelu(x + h)

    class VesselNet(nn.Module):
        """Predicts the added fraction of EVERY cell; the window share is their
        energy-weighted sum, exactly as the competition target is defined."""

        def __init__(self, c, p):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(5, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU())
            self.blocks = nn.Sequential(*[Block(c, d, p) for d in (1, 2, 4, 1)])
            self.context = nn.Sequential(nn.Linear(2 * c, c), nn.GELU(), nn.Dropout(p))
            self.cell = nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.GELU(), nn.Conv2d(c, 1, 1))
            self.presence = nn.Linear(c, 1)
            self.decoder = nn.Conv2d(c, 1, 1)          # self-supervised pretraining

        def forward(self, img, w):
            h = self.blocks(self.stem(img))
            g = self.context(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))
            a = torch.sigmoid(self.cell(torch.cat(
                [h, g[:, :, None, None].expand_as(h)], 1)))[:, 0]
            return (a * w).sum((1, 2)), a, self.presence(g)[:, 0]


def device_setup(cfg):
    if resolve_device(cfg) == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.gpu_mem_gb / total))
        return torch.device("cuda")
    return torch.device("cpu")


def predict_cnn(models, db, dev, batch=1024):
    """Average of all seed models: (share, presence)."""
    share, pres = np.zeros(len(db)), np.zeros(len(db))
    for i in range(0, len(db), batch):
        img, w = (torch.from_numpy(a).to(dev) for a in to_images(db[i:i + batch]))
        with torch.no_grad():
            for m in models:
                m.eval()
                s, _, p = m(img, w)
                share[i:i + batch] += s.cpu().numpy() / len(models)
                pres[i:i + batch] += torch.sigmoid(p).cpu().numpy() / len(models)
    return share, pres


def train_cnn(X, y, split, bg_train, mixer, cfg, out: Path, store: Store):
    """Early stopping on validation score, best weights saved, resumable, time-limited."""
    dev = device_setup(cfg)
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    tr = np.random.default_rng(cfg.seed).choice(tr, min(len(tr), 2000), replace=False)
    mark = fingerprint(y, X[:200], cfg.width, cfg.batch_size, cfg.samples_per_epoch, cfg.lr,
                       cfg.dropout, cfg.weight_decay, cfg.cell_loss, cfg.seed)
    started = time.monotonic()
    budget = cfg.cnn_max_minutes * 60 if cfg.cnn_max_minutes else float("inf")
    epoch_seconds = 0.0
    models, histories = [], []

    for k in range(cfg.cnn_seeds):
        best_rel, ck_rel = f"models/cnn_seed{k}.pt", f"checkpoints/cnn_seed{k}.ckpt"
        torch.manual_seed(cfg.seed + k)
        rng = np.random.default_rng(cfg.seed + 1000 * k)
        model = VesselNet(cfg.width, cfg.dropout).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=max(cfg.patience // 3, 1))

        state = None
        found = store.find(ck_rel) if cfg.resume else None
        if found is not None and store.find(best_rel) is not None:
            try:
                # your own checkpoint: weights_only=False is needed for the RNG state
                state = torch.load(found, map_location=dev, weights_only=False)
                if state["mark"] != mark:
                    log.info("seed %d: checkpoint belongs to other data/settings, ignored", k)
                    state = None
            except Exception as exc:
                log.warning("seed %d: unreadable checkpoint (%s)", k, exc)
                state = None

        if state is None and k > 0 and budget - (time.monotonic() - started) < 3 * epoch_seconds:
            log.info("time limit: seed %d not started", k)
            break

        if state is not None:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            rng.bit_generator.state = state["rng"]
            torch.set_rng_state(state["torch_rng"].cpu())
            ema, history, step = state["ema"], state["history"], state["step"]
            best, wait, first, done = state["best"], state["wait"], state["epoch"], state["done"]
            log.info("seed %d resumed after epoch %d (best %.4f)", k, first, 1 - best)
        else:
            for _ in range(cfg.ssl_epochs):    # masked reconstruction, unlabelled SA data
                model.train()
                order = rng.permutation(len(bg_train))
                for i in tqdm(range(0, len(order) - 1, cfg.batch_size), desc="pretrain",
                              leave=False):
                    idx = order[i:i + cfg.batch_size]
                    if len(idx) < 2:
                        continue
                    img = torch.from_numpy(to_images(bg_train[idx])[0]).to(dev)
                    hide = (torch.rand_like(img[:, :1]) < 0.25).float() * img[:, 4:5]
                    masked = img.clone()
                    masked[:, [0, 1, 2, 4]] *= 1 - hide
                    rec = model.decoder(model.blocks(model.stem(masked)))
                    loss = (((rec - img[:, :1]) ** 2) * hide).sum() / hide.sum().clamp(min=1)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if time.monotonic() - started > 0.2 * budget:
                        break
            ema = {n: v.detach().clone() for n, v in model.state_dict().items()}
            history, step, best, wait, first, done = [], 0, np.inf, 0, 0, False

        for ep in range(first, 0 if done else cfg.epochs):
            if not memory_ok(cfg):
                log.warning("memory limit reached; stopping at epoch %d", ep)
                break
            t0 = time.monotonic()
            model.train()
            n_batches = max(cfg.samples_per_epoch // cfg.batch_size, 1)
            for _ in tqdm(range(n_batches), desc=f"seed {k} epoch {ep + 1}", leave=False):
                xb, yb, cb, _, _ = mixer.draw(cfg.batch_size, rng, augment=True)
                img, w = (torch.from_numpy(a).to(dev) for a in to_images(xb))
                tg, cells = torch.from_numpy(yb).to(dev), torch.from_numpy(cb).to(dev)
                share, a, pres = model(img, w)
                obs = img[:, 4]
                loss = (nn.functional.mse_loss(share, tg)
                        + cfg.cell_loss * (((a - cells) ** 2) * obs).sum() / obs.sum()
                        + 0.01 * nn.functional.binary_cross_entropy_with_logits(
                            pres, (tg > 0).float()))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                alpha = max(0.02, 10 / (step + 10))          # EMA warm-up
                step += 1
                with torch.no_grad():                        # weight averaging
                    for n, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[n].lerp_(v, alpha)
                        else:
                            ema[n].copy_(v)
            raw = {n: v.detach().clone() for n, v in model.state_dict().items()}
            model.load_state_dict(ema)                       # evaluate averaged weights
            r_tr = rmse(y[tr], predict_cnn([model], X[tr], dev)[0])
            r_va = rmse(y[va], predict_cnn([model], X[va], dev)[0])
            sched.step(r_va)
            improved = r_va < best - cfg.min_delta
            if r_va < best:                  # ALWAYS keep the highest validation score
                store.save(best_rel, lambda f: torch.save(model.state_dict(), f))
            wait = 0 if improved else wait + 1
            best = min(best, r_va)
            model.load_state_dict(raw)
            epoch_seconds = time.monotonic() - t0
            history.append({"seed": k, "epoch": ep + 1, "train": 1 - r_tr, "val": 1 - r_va,
                            "lr": opt.param_groups[0]["lr"], "seconds": epoch_seconds})
            log.info("seed %d epoch %3d train %.4f val %.4f best %.4f (%.0f s, no gain %d/%d)",
                     k, ep + 1, 1 - r_tr, 1 - r_va, 1 - best, epoch_seconds, wait, cfg.patience)
            early = wait >= cfg.patience
            out_of_time = time.monotonic() - started + epoch_seconds > budget
            done = early or ep + 1 == cfg.epochs
            snapshot = {"mark": mark, "model": raw, "ema": ema, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "history": history, "step": step,
                        "best": best, "wait": wait, "epoch": ep + 1, "done": done}
            store.save(ck_rel, lambda f: torch.save(snapshot, f))
            if early:
                log.info("seed %d: early stop at epoch %d", k, ep + 1)
                break
            if out_of_time:
                log.info("seed %d: time limit after epoch %d, best weights kept", k, ep + 1)
                break

        saved = store.find(best_rel)
        if saved is None:
            break
        model.load_state_dict(torch.load(saved, map_location=dev, weights_only=True))
        model.seed_id = k
        model.val_rmse = rmse(y[va], predict_cnn([model], X[va], dev)[0])
        models.append(model)
        histories.append(pd.DataFrame(history))
        force_cleanup(f"cnn seed {k}")
    if not models:
        raise RuntimeError("no CNN model was trained")
    history = pd.concat(histories, ignore_index=True)
    history.to_csv(out / "cnn_history.csv", index=False)

    champion = min(models, key=lambda m: m.val_rmse)
    store.save("models/cnn_best.pt", lambda f: torch.save(champion.state_dict(), f))
    average = rmse(y[va], predict_cnn(models, X[va], dev)[0])
    log.info("CNN val: seed average %.4f, best single seed %.4f", 1 - average,
             1 - champion.val_rmse)
    if champion.val_rmse < average:
        models = [champion]
    return models, dev, history


# -------------------------------------------------------------- classical models
def tune_models(F, y, split, meta, cfg, F_val, y_val, out: Path):
    """Random search on TRAIN rows only, folds grouped by passage source."""
    tr = np.flatnonzero(split == "train")
    rng = np.random.default_rng(cfg.seed)
    sub = rng.choice(tr, min(len(tr), cfg.tune_rows), replace=False)
    groups = meta["ref_group"].to_numpy()[sub]
    folds = min(cfg.cv_folds, len(np.unique(groups)))
    space = {
        "hgb": lambda: dict(learning_rate=float(rng.choice([0.03, 0.06, 0.1])),
                            max_leaf_nodes=int(rng.choice([15, 31, 63])),
                            min_samples_leaf=int(rng.choice([20, 60, 150])),
                            l2_regularization=float(rng.choice([0.0, 0.5, 2.0])),
                            max_iter=int(rng.choice([300, 600])), early_stopping=False, random_state=cfg.seed),
    }
    build = {"hgb": lambda p: HistGradientBoostingRegressor(**p)}
    best_models, cv_rows = {}, []
    for name in space:
        best = (np.inf, None)
        for trial in tqdm(range(cfg.n_search), desc=f"search {name}"):
            params = space[name]()
            scores = []
            for a, b in GroupKFold(folds).split(F[sub], y[sub], groups):
                m = build[name](params).fit(F[sub][a], y[sub][a])
                scores.append(rmse(y[sub][b], m.predict(F[sub][b])))
                del m
            cv_rows.append({"model": name, "trial": trial, "cv_rmse": np.mean(scores),
                            "cv_std": np.std(scores), "params": json.dumps(params)})
            if np.mean(scores) < best[0]:
                best = (np.mean(scores), params)
            gc.collect()
        # Early stopping: grow past the search value, keep the best validation iteration.
        params = dict(best[1], max_iter=int(best[1]["max_iter"] * 1.5))
        model = build[name](params).fit(F[tr], y[tr])
        curve = np.array([rmse(y_val, np.clip(p, 0, 1)) for p in model.staged_predict(F_val)])
        peak = int(np.argmin(curve)) + 1
        pd.DataFrame({"iteration": np.arange(1, len(curve) + 1), "val": 1 - curve}) \
          .to_csv(out / "hgb_curve.csv", index=False)
        log.info("boosted trees: best iteration %d of %d, val %.4f", peak, len(curve),
                 1 - curve[peak - 1])
        best_models[name] = build[name](dict(params, max_iter=peak)).fit(F[tr], y[tr])
        del model
        force_cleanup(f"fitted {name}")
    return best_models, pd.DataFrame(cv_rows)


def leave_station_out(F, y, split, meta, cfg) -> pd.DataFrame:
    """Transfer check on train rows: fit on other stations, score the held-out one."""
    tr = np.flatnonzero(split == "train")
    st = meta["station"].to_numpy()[tr]
    rows = []
    for s in tqdm(sorted(np.unique(st)), desc="leave-station-out"):
        fit, ev = tr[st != s], tr[st == s]
        if len(fit) < 100 or len(ev) < 30:
            continue
        m = HistGradientBoostingRegressor(max_iter=cfg.loso_iter, random_state=cfg.seed).fit(F[fit], y[fit])
        rows.append({"station": s, "n": len(ev),
                     "score": 1 - rmse(y[ev], np.clip(m.predict(F[ev]), 0, 1)),
                     "constant_score": 1 - rmse(y[ev], np.full(len(ev), y[fit].mean()))})
        del m
        gc.collect()
    return pd.DataFrame(rows)


class Ensemble:
    """Holds everything needed to reproduce predictions in a fresh process."""

    def __init__(self, scaler, imputer, pca, regressors, clf, weights, cnn, dev):
        self.scaler, self.imputer, self.pca = scaler, imputer, pca
        self.regressors, self.clf, self.weights = regressors, clf, weights
        self.cnn, self.dev = cnn, dev

    def matrix(self, db):
        F = featurise(db)
        z = self.scaler.transform(self.imputer.transform(F))
        full = np.hstack([F.to_numpy(np.float32), self.pca.transform(z).astype(np.float32)])
        return F, full, np.clip(z, -8, 8).astype(np.float32)

    def members(self, db, full, z):
        preds = {k: np.clip(m.predict(full), 0, 1) for k, m in self.regressors.items()}
        presence = self.clf.predict_proba(full)[:, 1]
        if self.cnn is not None:
            preds["cnn"], p = predict_cnn(self.cnn, db, self.dev)
            presence = 0.5 * (presence + p)
        return preds, presence

    def predict(self, db):
        _, full, z = self.matrix(db)
        preds, presence = self.members(db, full, z)
        share = sum(self.weights[k] * preds[k] for k in self.weights)
        return np.clip(share, 0, 1), np.clip(presence, 0, 1)

    def save(self, out: Path):
        joblib.dump({"scaler": self.scaler, "imputer": self.imputer, "pca": self.pca,
                     "regressors": self.regressors, "clf": self.clf, "weights": self.weights,
                     "cnn_ids": [] if self.cnn is None else [m.seed_id for m in self.cnn],
                     "width": None if self.cnn is None else self.cnn[0].stem[0].out_channels},
                    out / "models" / "ensemble.joblib", compress=3)

    @classmethod
    def load(cls, out: Path, cfg):
        d = joblib.load(out / "models" / "ensemble.joblib")   # only load your own files
        cnn = dev = None
        if d["cnn_ids"]:
            if torch is None:
                raise ImportError("This bundle contains a CNN: pip install torch")
            dev = device_setup(cfg)
            cnn = []
            for k in d["cnn_ids"]:
                m = VesselNet(d["width"], cfg.dropout).to(dev)
                m.load_state_dict(torch.load(out / "models" / f"cnn_seed{k}.pt",
                                             map_location=dev, weights_only=True))
                m.seed_id = k
                cnn.append(m)
        return cls(d["scaler"], d["imputer"], d["pca"], d["regressors"], d["clf"],
                   d["weights"], cnn, dev)


def fit_all(X, y, split, meta, bg, bg_split, aug, mixer, cfg, out, plot, store):
    tr, va = split == "train", split == "val"
    Xa, ya, meta_a = aug
    F = featurise(X)                                     # fixed evaluation mixtures
    Fa = featurise(Xa)                                   # augmented training mixtures
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(Fa)
    scaler = StandardScaler().fit(imputer.transform(Fa))                # train sources only
    za = np.clip(scaler.transform(imputer.transform(Fa)), -8, 8).astype(np.float32)
    z = np.clip(scaler.transform(imputer.transform(F)), -8, 8).astype(np.float32)
    pca = PCA(n_components=min(16, za.shape[1], len(za)), random_state=cfg.seed).fit(za)
    full = np.hstack([F.to_numpy(np.float32), pca.transform(z).astype(np.float32)])
    full_a = np.hstack([Fa.to_numpy(np.float32), pca.transform(za).astype(np.float32)])
    force_cleanup("features")

    all_train = np.full(len(ya), "train")
    mark = fingerprint(y, ya, full_a[:200], full[:200], cfg.n_search, cfg.cv_folds,
                       cfg.tune_rows, cfg.loso_iter, cfg.seed, sklearn.__version__)
    found = store.find("checkpoints/trees.joblib") if cfg.resume else None
    saved = joblib.load(found) if found is not None else None
    if saved is not None and saved["mark"] == mark:
        log.info("boosted trees restored from checkpoint")
        regressors, clf, loso = saved["regressors"], saved["clf"], saved["loso"]
    else:
        regressors, cv = tune_models(full_a, ya, all_train, meta_a, cfg, full[va], y[va], out)
        cv.to_csv(out / "cv_search.csv", index=False)
        loso = leave_station_out(full_a, ya, all_train, meta_a, cfg)
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05,
                                             l2_regularization=1.0, class_weight="balanced",
                                             random_state=cfg.seed).fit(full_a, (ya > 0))
        saved = {"mark": mark, "regressors": regressors, "clf": clf, "loso": loso}
        store.save("checkpoints/trees.joblib", lambda f: joblib.dump(saved, f, compress=3))
    loso.to_csv(out / "leave_station_out.csv", index=False)
    del full_a, za
    cnn = dev = history = None
    if cfg.use_cnn and torch is not None:
        try:
            bi = np.flatnonzero(bg_split == "train")
            bi = np.random.default_rng(cfg.seed).choice(bi, min(len(bi), 30_000), replace=False)
            try:
                cnn, dev, history = train_cnn(X, y, split, bg[bi], mixer, cfg, out, store)
            except RuntimeError as exc:
                if cfg.device != "cuda":
                    raise
                log.warning("GPU training failed (%s); retrying on CPU", str(exc)[:200])
                torch.cuda.empty_cache()
                cfg.device = "cpu"
                for key in ("width", "batch_size", "samples_per_epoch", "cnn_seeds",
                            "epochs", "patience", "ssl_epochs"):
                    setattr(cfg, key, CPU_PROFILE[key])
                cnn, dev, history = train_cnn(X, y, split, bg[bi], mixer, cfg, out, store)
        except OSError:
            raise                                      # storage failure: stop, do not degrade
        except Exception as exc:                       # keep the classical ensemble
            log.exception("CNN failed, continuing without it: %s", exc)
            cnn = dev = history = None
    force_cleanup("models")

    ens = Ensemble(scaler, imputer, pca, regressors, clf, {}, cnn, dev)
    preds, _ = ens.members(X[va], full[va], z[va])
    names = list(preds)
    w, _ = nnls(np.column_stack([preds[k] for k in names]), y[va])         # stacking on val
    w = w / w.sum() if w.sum() > 0 else np.ones(len(names)) / len(names)
    candidates = {n: {m: float(m == n) for m in names} for n in names}
    candidates["blend"] = dict(zip(names, map(float, w)))
    scores = {c: 1 - rmse(y[va], np.clip(sum(ws[m] * preds[m] for m in names), 0, 1))
              for c, ws in candidates.items()}
    winner = max(scores, key=scores.get)               # highest validation score is saved
    ens.weights = candidates[winner]
    log.info("validation scores %s -> saving '%s' %s",
             {k: round(v, 4) for k, v in scores.items()}, winner,
             {k: round(v, 3) for k, v in ens.weights.items()})
    (out / "models" / "best_model.json").write_text(json.dumps(
        {"selected": winner, "val_scores": scores, "weights": ens.weights}, indent=2))
    ens.save(out)

    # Baselines
    constant = float(y[tr].mean())
    energy = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0)).fit(
        energy_features(F[tr]), y[tr])
    joblib.dump({"constant": constant, "energy": energy}, out / "models" / "baselines.joblib")

    # Independent evaluation of every split; holdout is touched only here.
    rows, store = [], {}
    for s in SPLIT_FRACS:
        m = split == s
        members, presence = ens.members(X[m], full[m], z[m])
        final = np.clip(sum(ens.weights[k] * members[k] for k in ens.weights), 0, 1)
        everyone = {"ensemble": final, **members,
                    "baseline_constant": np.full(m.sum(), constant),
                    "baseline_energy": np.clip(energy.predict(energy_features(F[m])), 0, 1)}
        for name, p in everyone.items():
            pres = presence if name == "ensemble" else p
            rows.append({"split": s, "model": name, **evaluate(y[m], p, pres)})
        store[s] = (y[m], final, presence)
    # Overall = all splits pooled; includes training rows, so it is optimistic.
    store["overall"] = tuple(np.concatenate([store[s][i] for s in SPLIT_FRACS]) for i in range(3))
    rows.append({"split": "overall", "model": "ensemble", **evaluate(*store["overall"])})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)

    imp = permutation_importance(regressors["hgb"], full[va][:1500], y[va][:1500], n_repeats=3,
                                 random_state=cfg.seed, scoring="neg_root_mean_squared_error")
    names_all = list(F.columns) + [f"pca_{i}" for i in range(pca.n_components_)]
    importance = pd.Series(imp.importances_mean, index=names_all).sort_values(ascending=False)
    importance.to_csv(out / "feature_importance.csv")

    station = meta["station"].to_numpy()
    rows_st = []
    for s in SPLIT_FRACS:
        yt, p, pres = store[s]
        st = station[split == s]
        for name in np.unique(st):
            k = st == name
            if k.sum() >= 30:
                rows_st.append({"split": s, "station": name,
                                **evaluate(yt[k], p[k], pres[k])})
    pd.DataFrame(rows_st).to_csv(out / "metrics_by_station.csv", index=False)
    model_plots(plot, store, metrics, loso, history, importance, split, y, z, cfg)
    overfit_report(metrics, loso, out)
    return ens, energy


def overfit_report(metrics, loso, out: Path):
    m = metrics[metrics.model == "ensemble"].set_index("split")
    base = metrics[(metrics.model == "baseline_constant")].set_index("split")
    lines = ["# Generalisation report (train row = seen sources, new mixtures)", "", m[["n", "score_1_minus_rmse", "rmse", "bias",
             "pearson_r", "within_0.05", "within_0.10", "presence_auc"]].round(4).to_string(), ""]
    for s in ("val", "test", "holdout"):
        gap = m.loc[s, "rmse"] - m.loc["train", "rmse"]
        skill = 1 - m.loc[s, "rmse"] / base.loc[s, "rmse"]
        lines.append(f"{s}: RMSE gap vs train {gap:+.4f}; skill vs constant {skill:.1%}")
        if gap > 0.02:
            lines.append("  -> unseen sources are harder: add independent vessel recordings first, "
                         "then regularise")
        if skill < 0.10:
            lines.append("  -> little skill over constant: check references and band coverage")
        if m.loc[s, "score_1_minus_rmse"] < 0.99:
            lines.append("  -> 0.99 target not met (reported as is)")
    if len(loso):
        lines += ["", "Leave-station-out:", loso.round(4).to_string(index=False)]
    lines += ["", "Synthetic scores do not establish accuracy on natural vessel activity."]
    (out / "generalisation_report.md").write_text("\n".join(lines))
    log.info("\n%s", "\n".join(lines))


# ------------------------------------------------------------------------ plots
def eda_plots(plot: Plotter, bg, info, y, split, meta, test_x):
    idx = np.random.default_rng(0).choice(len(bg), min(len(bg), 20_000), replace=False)
    sub, st = bg[idx], info["station"].to_numpy()[idx]
    stations = sorted(np.unique(st))
    plt.figure(figsize=(10, 6))
    for s in stations:
        plt.semilogx(BANDS_HZ, np.nanmedian(sub[st == s], axis=(0, 1)), label=s)
    plt.xlabel("Band centre (Hz)"), plt.ylabel("Median level (export dB)")
    plt.title("Median spectrum by station (not cross-calibrated)"), plt.legend(fontsize=7)
    plot.done("eda_station_spectra")

    miss = np.array([np.isnan(sub[st == s]).mean(axis=(0, 1)) for s in stations])
    plt.figure(figsize=(10, 4))
    plt.imshow(miss, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    plt.yticks(range(len(stations)), stations, fontsize=7)
    plt.xticks(range(0, 25, 3), [f"{f:.0f}" for f in BANDS_HZ[::3]])
    plt.xlabel("Hz"), plt.colorbar(label="missing fraction"), plt.title("Missing data")
    plot.done("eda_missingness")

    level = np.nanmedian(bg[:, :, 3:7].reshape(len(bg), -1), axis=1)   # ~63-125 Hz
    d = info.assign(level=level, hour=pd.DatetimeIndex(info.t0).hour,
                    month=pd.DatetimeIndex(info.t0).to_period("M").astype(str))
    for key, tag in (("hour", "eda_diurnal"), ("month", "eda_monthly")):
        tab = d.pivot_table(index="station", columns=key, values="level", aggfunc="median")
        tab = tab.sub(tab.median(axis=1), axis=0)
        plt.figure(figsize=(11, 4))
        plt.imshow(tab, aspect="auto", cmap="coolwarm")
        plt.yticks(range(len(tab)), tab.index, fontsize=7)
        step = max(len(tab.columns) // 16, 1)
        plt.xticks(range(0, len(tab.columns), step), tab.columns[::step], rotation=90, fontsize=7)
        plt.colorbar(label="dB re station median"), plt.title(f"63-125 Hz anomaly by {key}")
        plot.done(tag)

    corr = pd.DataFrame(sub.reshape(-1, N_BAND)).sample(min(50_000, len(sub) * 15),
                                                        random_state=0).corr()
    plt.figure(figsize=(6, 5))
    plt.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm"), plt.colorbar()
    plt.title("Band-to-band correlation"), plt.xlabel("band"), plt.ylabel("band")
    plot.done("eda_band_correlation")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for s in SPLIT_FRACS:
        ax[0].hist(y[split == s], bins=30, histtype="step", density=True, label=s)
    ax[0].set(title="Target share by split", xlabel="share_added_vessel"), ax[0].legend()
    vc = meta["split"].value_counts().reindex(list(SPLIT_FRACS))
    ax[1].bar(vc.index, vc.values), ax[1].set(title="Rows per split")
    plot.done("eda_target_and_splits")

    if test_x is not None:
        plt.figure(figsize=(9, 5))
        for arr, label in ((sub, "SA background"), (test_x, "Test.csv")):
            plt.semilogx(BANDS_HZ, np.nanmedian(arr, axis=(0, 1)), label=label)
        plt.legend(), plt.xlabel("Hz"), plt.ylabel("dB"), plt.title("Domain comparison")
        plot.done("eda_domain_comparison")


def model_plots(plot, store, metrics, loso, history, importance, split, y, z, cfg):
    for s, (yt, p, pres) in store.items():
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
        ax[0].hexbin(yt, p, gridsize=45, bins="log", extent=(0, 1, 0, 1))
        ax[0].plot([0, 1], [0, 1], "r--")
        ax[0].set(title=f"{s}: score {1 - rmse(yt, p):.4f}", xlabel="true", ylabel="predicted")
        ax[1].hist(p - yt, bins=60), ax[1].set(title="Residuals", xlabel="predicted - true")
        bins = np.clip((yt * 10).astype(int), 0, 9)
        ax[2].bar(np.arange(10) / 10 + 0.05,
                  [rmse(yt[bins == b], p[bins == b]) if (bins == b).any() else 0
                   for b in range(10)], width=0.09)
        ax[2].set(title="RMSE by true-share bin", xlabel="true share")
        plot.done(f"eval_{s}")

    plt.figure(figsize=(6, 5))
    for s in ("val", "test", "holdout"):
        yt, _, pres = store[s]
        if len(np.unique(yt > 0)) == 2:
            fpr, tpr, _ = roc_curve(yt > 0, pres)
            plt.plot(fpr, tpr, label=f"{s} AUC {roc_auc_score(yt > 0, pres):.3f}")
    plt.plot([0, 1], [0, 1], "k:"), plt.legend(), plt.title("Presence ROC")
    plot.done("eval_roc")

    piv = metrics.pivot_table(index="split", columns="model", values="score_1_minus_rmse")
    piv.reindex([*SPLIT_FRACS, "overall"]).plot.bar(figsize=(11, 5), rot=0)
    plt.ylabel("1 - RMSE"), plt.title("Score by split and model"), plt.legend(fontsize=7)
    plot.done("eval_score_by_split")

    m = metrics[metrics.model == "ensemble"].set_index("split")
    gaps = m.loc[["val", "test", "holdout"], "rmse"] - m.loc["train", "rmse"]
    plt.figure(figsize=(6, 4))
    plt.bar(gaps.index, gaps.values), plt.axhline(0.02, color="r", ls="--", label="warning")
    plt.title("Generalisation gap (RMSE - train RMSE)"), plt.legend()
    plot.done("eval_generalisation_gap")

    tol = np.linspace(0.01, 0.3, 40)
    plt.figure(figsize=(7, 4))
    for s in ("val", "test", "holdout"):
        yt, p, _ = store[s]
        plt.plot(tol, [np.mean(np.abs(p - yt) <= t) for t in tol], label=s)
    plt.xlabel("tolerance"), plt.ylabel("fraction within"), plt.legend()
    plt.title("Tolerance curve")
    plot.done("eval_tolerance")

    if history is not None and len(history):
        plt.figure(figsize=(9, 4.5))
        for seed, h in history.groupby("seed"):
            top = h.val.idxmax()
            plt.plot(h.epoch, h.train, ls="--", alpha=0.6, label=f"train, seed {seed}")
            plt.plot(h.epoch, h.val, label=f"val, seed {seed}")
            plt.scatter(h.epoch[top], h.val[top], marker="*", s=180, color="r",
                        label=f"peak {h.val[top]:.4f}")
        plt.xlabel("epoch"), plt.ylabel("1 - RMSE"), plt.legend(fontsize=7)
        plt.title("CNN training (best weights are saved)")
        plot.done("train_curves")
    curve_file = plot.dir.parent / "hgb_curve.csv"
    if curve_file.exists():
        c = pd.read_csv(curve_file)
        top = c.val.idxmax()
        plt.figure(figsize=(8, 4))
        plt.plot(c.iteration, c.val)
        plt.scatter(c.iteration[top], c.val[top], marker="*", s=180, color="r",
                    label=f"peak {c.val[top]:.4f} at {c.iteration[top]}")
        plt.xlabel("boosting iteration"), plt.ylabel("validation 1 - RMSE"), plt.legend()
        plot.done("train_curves_trees")
    if len(loso):
        loso.set_index("station")[["score", "constant_score"]].plot.bar(figsize=(10, 4))
        plt.title("Leave-station-out (train rows)"), plt.ylabel("1 - RMSE")
        plot.done("eval_leave_station_out")
    importance.head(25)[::-1].plot.barh(figsize=(8, 7))
    plt.title("Permutation importance (validation, boosted trees)")
    plot.done("eval_feature_importance")

    idx = np.random.default_rng(cfg.seed).choice(len(y), min(len(y), 1500), replace=False)
    perp = min(30, max(5, len(idx) // 20))
    emb = TSNE(n_components=2, perplexity=perp, random_state=cfg.seed,
               init="pca").fit_transform(z[idx])                # visualisation only
    pc = PCA(2, random_state=cfg.seed).fit_transform(z[idx])
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, pts, title in ((ax[0], pc, "PCA"), (ax[1], emb, "t-SNE")):
        sc = a.scatter(*pts.T, c=y[idx], s=6)
        a.set_title(f"{title} of features, colour = true share")
    fig.colorbar(sc, ax=ax[1])
    plot.done("eda_embeddings")


def check_domain_relevance(ens, X_train, test_x, out: Path, seed: int):
    """Diagnostic only (nothing is fitted back into the models): can a classifier
    tell synthetic training windows from Test.csv windows?  0.5 = indistinguishable."""
    n = min(len(X_train), len(test_x), 3000)
    rng = np.random.default_rng(seed)
    A = ens.matrix(X_train[rng.choice(len(X_train), n, replace=False)])[1]
    B = ens.matrix(test_x[rng.choice(len(test_x), n, replace=False)])[1]
    Z, lab = np.vstack([A, B]), np.r_[np.zeros(n), np.ones(n)]
    order = rng.permutation(2 * n)
    half = np.array_split(order, 2)
    aucs = []
    for a, b in (half, half[::-1]):
        m = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(Z[a], lab[a])
        aucs.append(roc_auc_score(lab[b], m.predict_proba(Z[b])[:, 1]))
    auc = float(np.mean(aucs))
    names = list(featurise(X_train[:64]).columns)
    m = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(Z[half[0]], lab[half[0]])
    imp = permutation_importance(m, Z[half[1]][:1500], lab[half[1]][:1500], n_repeats=2,
                                 random_state=seed, scoring="roc_auc").importances_mean
    names += [f"pca_{i}" for i in range(Z.shape[1] - len(names))]
    top = {names[i]: round(float(imp[i]), 4) for i in np.argsort(imp)[::-1][:12]}
    miss = pd.DataFrame({"band_hz": BANDS_HZ.round(1),
                         "train_missing": np.isnan(X_train).mean(axis=(0, 1)),
                         "test_missing": np.isnan(test_x).mean(axis=(0, 1))})
    miss.to_csv(out / "domain_missingness.csv", index=False)
    (out / "domain_check.json").write_text(json.dumps(
        {"adversarial_auc": auc, "top_separating_features": top,
         "train_missing_overall": float(np.isnan(X_train).mean()),
         "test_missing_overall": float(np.isnan(test_x).mean())}, indent=2))
    log.info("most different features: %s", list(top)[:6])
    log.info("domain check AUC %.3f (%s)", auc,
             "large shift: revisit references/share prior" if auc > 0.75 else "acceptable")


# ------------------------------------------------------- maps and real cases
def norm_station(text) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^\s*0+", "", str(text).lower()))


def station_table(root: Path, cfg: Config) -> pd.DataFrame | None:
    path = find_file(root, ["stations.csv"], root / cfg.sa_dir_name / "stations.csv")
    if path is None:
        return None
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    pick = lambda *names: next((cols[n] for n in names if n in cols), None)
    ids = [c for c in (pick("site", "station", "station_id", "site_id"),
                       pick("site_name", "name")) if c]
    lat = pick("lat", "latitude", "latitude_candidate")
    lon = pick("lon", "longitude", "long", "lng", "longitude_candidate")
    if not (ids and lat and lon):
        log.warning("stations.csv columns not recognised: %s", list(df.columns))
        return None
    rows = []
    for _, r in df.iterrows():
        for c in ids:
            rows.append({"key": norm_station(r[c]), "lat": r[lat], "lon": r[lon],
                         "coordinate_status": r.get("coordinate_status", "")})
    return pd.DataFrame(rows).drop_duplicates("key")


def block_bootstrap_ci(values, days, seed, n=500):
    daily = pd.Series(values).groupby(days).mean().to_numpy()
    rng = np.random.default_rng(seed)
    means = [rng.choice(daily, len(daily)).mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def pressure_maps(ens, energy, bg, info, bg_split, cfg, root, out, plot):
    """Relative proxies on REAL data from holdout blocks only (never seen by models)."""
    (out / "maps").mkdir(exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    pool = info[bg_split == "holdout"]
    take = np.concatenate([rng.choice(g.index, min(len(g), cfg.map_windows_per_station),
                                      replace=False) for _, g in pool.groupby("station")])
    share, presence = ens.predict(bg[take])
    F = featurise(bg[take])
    low = bg[take][:, :, 3:7]                           # 63, 79, 100, 126 Hz
    low_db = 10 * np.log10(np.nanmean(10 ** (low / 10), axis=(1, 2)))
    r = info.loc[take].reset_index(drop=True)
    r["inferred_added_like_share"] = share
    r["evidence_score"] = presence
    r["baseline_energy_share"] = np.clip(energy.predict(energy_features(F)), 0, 1)
    r["total_level_63_125_db"] = low_db
    r["level_anomaly_db"] = low_db - r.groupby("station")["total_level_63_125_db"].transform("median")
    r["bg_index"] = take
    r.to_csv(out / "maps" / "window_outputs.csv", index=False)

    rows = []
    for s, g in r.groupby("station"):
        day = pd.DatetimeIndex(g.t0).date
        lo, hi = block_bootstrap_ci(g.inferred_added_like_share.to_numpy(), day, cfg.seed)
        rows.append({"station": s, "windows": len(g), "days": len(set(day)),
                     "first": g.t0.min(), "last": g.t0.max(),
                     "mean_inferred_share": g.inferred_added_like_share.mean(),
                     "ci95_low": lo, "ci95_high": hi,
                     "median_level_63_125_db": g.total_level_63_125_db.median(),
                     "p90_minus_median_db": g.level_anomaly_db.quantile(0.9)})
    summ = pd.DataFrame(rows)
    stations = station_table(root, cfg)
    if stations is not None:
        summ["key"] = summ.station.map(norm_station)
        summ = summ.merge(stations, on="key", how="left").drop(columns="key")
        if summ.lat.isna().any():
            log.warning("stations without coordinates (ID mismatch?): %s",
                        list(summ.station[summ.lat.isna()]))
    summ.to_csv(out / "maps" / "station_summary.csv", index=False)

    plt.figure(figsize=(10, 4.5))
    err = np.maximum([summ.mean_inferred_share - summ.ci95_low,
                      summ.ci95_high - summ.mean_inferred_share], 0)
    plt.bar(summ.station, summ.mean_inferred_share, yerr=err, capsize=3)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.title("Model-inferred added-vessel-like share (proxy, 95% day-bootstrap CI)")
    plot.done("map_station_share_ci")

    for value, tag in (("inferred_added_like_share", "map_time_inferred"),
                       ("level_anomaly_db", "map_time_total_sound")):
        r["month"] = pd.DatetimeIndex(r.t0).to_period("M").astype(str)
        tab = r.pivot_table(index="station", columns="month", values=value, aggfunc="mean")
        plt.figure(figsize=(11, 4.5))
        plt.imshow(tab, aspect="auto"), plt.colorbar(label=value)
        plt.yticks(range(len(tab)), tab.index, fontsize=7)
        step = max(len(tab.columns) // 18, 1)
        plt.xticks(range(0, len(tab.columns), step), tab.columns[::step], rotation=90, fontsize=7)
        plt.title(f"{value} by station and month (blank = no coverage)")
        plot.done(tag)

    if stations is not None and summ[["lat", "lon"]].notna().all(axis=1).any():
        g = summ.dropna(subset=["lat", "lon"])
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        for a, col, title in ((ax[0], "p90_minus_median_db",
                               "Total sound variability 63-125 Hz (P90 - median, dB)"),
                              (ax[1], "mean_inferred_share", "Inferred added-like share (proxy)")):
            sc = a.scatter(g.lon, g.lat, c=g[col], s=30 + 170 * g.windows / g.windows.max(),
                           edgecolor="k")
            for _, row in g.iterrows():
                a.annotate(row.station, (row.lon, row.lat), fontsize=7)
            a.set(title=title, xlabel="longitude", ylabel="latitude (approximate)")
            fig.colorbar(sc, ax=a)
        plot.done("map_geographic")
        try:
            import folium
            fm = folium.Map([g.lat.mean(), g.lon.mean()], zoom_start=6)
            for _, row in g.iterrows():
                folium.CircleMarker(
                    [row.lat, row.lon], radius=6 + 20 * float(row.mean_inferred_share),
                    popup=(f"{row.station}: inferred share {row.mean_inferred_share:.3f} "
                           f"[{row.ci95_low:.3f}, {row.ci95_high:.3f}], n={row.windows}, "
                           f"{row['first']} to {row['last']}. Proxy, not calibrated pressure."),
                    fill=True).add_to(fm)
            fm.save(str(out / "maps" / "pressure_proxy_map.html"))
        except ImportError:
            log.info("folium not installed: static maps only")
    real_cases(r, bg, summ, cfg, out, plot)
    force_cleanup("maps")


def real_cases(r, bg, summ, cfg, out, plot):
    """High-output windows plus a matched quiet control per station, from holdout blocks."""
    cases = []
    good = r[np.isfinite(bg[r.bg_index]).mean(axis=(1, 2)) > 0.6]
    for s, g in good.groupby("station"):
        g = g.sort_values("inferred_added_like_share")
        hi = g.tail(cfg.n_cases_per_station)
        for _, row in hi.iterrows():
            same_hour = g[(pd.DatetimeIndex(g.t0).hour == row.t0.hour)]
            control = (same_hour if len(same_hour) > 1 else g).iloc[0]
            cases += [("high", row), ("control", control)]
    table = []
    for n, (kind, row) in enumerate(cases):
        cid = f"case{n:02d}_{kind}"
        w = bg[row.bg_index]
        info = summ[summ.station == row.station].iloc[0]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1]})
        im = ax[0].imshow(w.T, origin="lower", aspect="auto")
        ax[0].set_yticks(range(0, 25, 4), [f"{f:.0f}" for f in BANDS_HZ[::4]])
        ax[0].set(xlabel="minute", ylabel="Hz", title=f"{cid} {row.station} {row.t0}")
        fig.colorbar(im, ax=ax[0], label="export dB")
        ax[1].bar(["model", "evidence", "energy\nbaseline"],
                  [row.inferred_added_like_share, row.evidence_score, row.baseline_energy_share])
        ax[1].set_ylim(0, 1)
        plot.done(f"{cid}")
        rec = {"case_id": cid, "station": row.station, "recorder": row.recorder,
               "start_export_clock": row.t0, "end_export_clock": row.t0 + pd.Timedelta("15min"),
               "lat": info.get("lat", np.nan), "lon": info.get("lon", np.nan),
               "model_share": row.inferred_added_like_share,
               "evidence_score": row.evidence_score,
               "baseline_energy_share": row.baseline_energy_share,
               "level_anomaly_db": row.level_anomaly_db, "map_station_mean": info.mean_inferred_share,
               "ais_match": "", "ais_time_offset_min": "", "ais_min_distance_km": "",
               "satellite_source_and_time": "", "port_record": "", "field_observation": "",
               "remaining_uncertainty": ""}
        table.append(rec)
    table = pd.DataFrame(table)
    table = table.astype({c: object for c in ("ais_match", "ais_time_offset_min",
                                              "ais_min_distance_km")})
    table = attach_ais(table, cfg)
    table.to_csv(out / "maps" / "case_corroboration.csv", index=False)


def attach_ais(table: pd.DataFrame, cfg: Config, radius_km: float = 10.0) -> pd.DataFrame:
    """Optional. AIS never enters the models; it only annotates real cases."""
    if not cfg.ais_csv:
        table["ais_match"] = "not checked"
        return table
    if cfg.ais_utc_offset_hours is None:
        log.warning("AIS ignored: verify the export clock and set --ais-utc-offset-hours")
        table["ais_match"] = "not checked (clock convention unverified)"
        return table
    ais = pd.read_csv(cfg.ais_csv)
    ais["t"] = (pd.to_datetime(ais["t"], utc=True).dt.tz_localize(None)
                + pd.Timedelta(hours=cfg.ais_utc_offset_hours))
    for i, c in table.iterrows():
        near = ais[(ais.t >= c.start_export_clock) & (ais.t < c.end_export_clock)]
        if len(near) and np.isfinite(c.lat):
            a = (np.sin(np.radians(near.lat - c.lat) / 2) ** 2 + np.cos(np.radians(c.lat))
                 * np.cos(np.radians(near.lat)) * np.sin(np.radians(near.lon - c.lon) / 2) ** 2)
            km = 12742 * np.arcsin(np.sqrt(a))
            hit = near[km <= radius_km]
            table.loc[i, "ais_min_distance_km"] = round(float(km.min()), 2)
            if len(hit):
                mid = c.start_export_clock + pd.Timedelta("7.5min")
                table.loc[i, "ais_match"] = f"{hit.mmsi.nunique()} vessel(s) within {radius_km} km"
                table.loc[i, "ais_time_offset_min"] = round(
                    float((hit.t - mid).abs().min().total_seconds() / 60), 1)
                continue
        table.loc[i, "ais_match"] = "none found (does not prove absence)"
    return table


# ------------------------------------------------------------------ submission
def write_submission(ens, test_ids, test_x, sample_path: Path | None, out: Path, plot, suffix=""):
    share, presence = ens.predict(test_x)
    pred = pd.DataFrame({"ID": test_ids, "share_added_vessel": share,
                         "score_added_vessel": presence})
    if sample_path is not None:
        sample = pd.read_csv(sample_path)
        sample["ID"] = sample["ID"].astype(str)
        sub = sample[["ID"]].merge(pred, on="ID", how="left")[list(sample.columns)]
    else:
        log.warning("sample submission not found; using Test.csv order")
        sub = pred
    vals = sub[["share_added_vessel", "score_added_vessel"]].to_numpy(float)
    assert len(sub) == sub.ID.nunique(), "duplicate IDs"
    assert np.isfinite(vals).all(), "missing or non-finite predictions (ID mismatch?)"
    assert ((vals >= 0) & (vals <= 1)).all(), "predictions outside [0, 1]"
    path = out / f"submission{suffix}.csv"
    sub.to_csv(path, index=False, float_format="%.6f")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(share, bins=50), ax[0].set_title("Test: predicted share")
    ax[1].hist(presence, bins=50), ax[1].set_title("Test: evidence score")
    plot.done("test_predictions")
    log.info("wrote %s (%d rows)", path, len(sub))


# ------------------------------------------------------------------ smoke test
def make_mock(root: Path, seed: int = 0) -> None:
    """Small fake dataset with the described layout. For code checks only."""
    if (root / "Test.csv").exists():
        return
    rng = np.random.default_rng(seed)
    sa = root / "SouthAfrica_Real AcousticsFiles"
    (sa / "acoustics").mkdir(parents=True, exist_ok=True)
    ext = root / "onc_zenodo"
    copy = root / "marine_acoustic_data" / "onc_zenodo"
    for d in (ext / "vtuad_wav_tug", ext / "vtuad_wav_background", copy / "vtuad_wav_tug"):
        d.mkdir(parents=True, exist_ok=True)
    cols = [f"TOL_{f:.1f}" if f < 100 else f"TOL_{f:.0f}" for f in BANDS_HZ]
    base = 95 - 12 * (np.log10(BANDS_HZ) - 1.5)
    for s in range(4):
        n = 15 * 700
        t = pd.date_range("2021-01-01", periods=700, freq="6h")
        t = np.concatenate([pd.date_range(x, periods=15, freq="1min") for x in t])
        lv = base + rng.normal(0, 4) + rng.normal(0, 2, (n, 1)) + rng.normal(0, 1.5, (n, 25))
        lv[rng.random(lv.shape) < 0.02] = np.nan
        df = pd.DataFrame(lv, columns=cols)
        df.insert(0, "station", f"S{s}")
        df.insert(1, "recorder", "R1")
        df.insert(2, "t", t)
        df.insert(3, "dur", 60)
        df.to_parquet(sa / "acoustics" / f"S{s}.parquet")
    pd.DataFrame({"station": [f"S{s}" for s in range(4)], "lat": [-34.1, -34.4, -33.9, -29.9],
                  "lon": [18.4, 21.0, 25.7, 31.1]}).to_csv(sa / "stations.csv", index=False)
    pd.DataFrame({"recorder": ["R1"]}).to_csv(sa / "recorders.csv", index=False)
    sr = 20_000
    for v in range(24):                                  # short WAV "passages"
        tt = np.arange(sr * 20) / sr
        env = 1 / (1 + ((tt - 10) / 4) ** 2)
        x = rng.normal(0, 0.05, len(tt)) + sum(
            0.1 * np.sin(2 * np.pi * rng.uniform(40, 600) * tt) for _ in range(4))
        wave = (x * env).astype(np.float32)
        sf.write(ext / "vtuad_wav_tug" / f"{v}.wav", wave, sr)
        shutil.copyfile(ext / "vtuad_wav_tug" / f"{v}.wav", copy / "vtuad_wav_tug" / f"{v}.wav")
    sf.write(ext / "vtuad_wav_background" / "0.wav", rng.normal(0, .02, sr).astype(np.float32), sr)
    pd.DataFrame({"path": [f"./vessel/{v}.wav" for v in range(24)], "label": "tug",
                  "MMSI": [316000000.0 + v // 2 for v in range(24)]}) \
      .to_csv(ext / "metadata.csv", index=False)
    names = [f"m{m:02d}_TOL_{f:.1f}" if f < 100 else f"m{m:02d}_TOL_{f:.0f}"
             for m in range(1, 16) for f in BANDS_HZ]
    x = np.tile(base, 15) + rng.normal(0, 3, (200, 375))
    ids = [f"ID_{i:04d}" for i in range(200)]
    pd.concat([pd.DataFrame({"ID": ids}), pd.DataFrame(x, columns=names)], axis=1) \
      .to_csv(root / "Test.csv", index=False)
    pd.DataFrame({"ID": ids, "share_added_vessel": 0.0, "score_added_vessel": 0.0}) \
      .to_csv(sa / "sample_submission.csv", index=False)


# ------------------------------------------------------------------------ main
def parse_args() -> Config:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-path")
    ap.add_argument("--out-dir")
    ap.add_argument("--mode", choices=["train", "infer"])
    ap.add_argument("--n-synthetic", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--cnn-max-minutes", type=float)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--ais-csv")
    ap.add_argument("--ais-utc-offset-hours", type=float)
    ap.add_argument("--config", help="JSON file overriding any Config field")
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    a, _ = ap.parse_known_args()                  # tolerates notebook kernel arguments
    cfg = Config()
    explicit = set()
    if a.config:
        for k, v in json.loads(Path(a.config).read_text()).items():
            explicit.add(k)
            if not hasattr(cfg, k):
                raise KeyError(f"unknown config key {k}")
            setattr(cfg, k, v)
    for k in ("root_path", "out_dir", "mode", "n_synthetic", "epochs", "ais_csv",
              "ais_utc_offset_hours", "device", "cnn_max_minutes"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
            explicit.add(k)
    cfg.use_cnn = cfg.use_cnn and not a.no_cnn
    cfg.show_plots = cfg.show_plots and not a.no_show
    cfg.resume = cfg.resume and not a.no_resume
    if a.smoke_test:
        cfg.smoke_test = True
        cfg.root_path, cfg.out_dir = "./smoke_data_v4", ""   # never touch real data
        cfg.n_synthetic, cfg.n_search, cfg.epochs, cfg.ssl_epochs = 3000, 2, 4, 1
        cfg.cv_folds, cfg.map_windows_per_station = 3, 300
        cfg.n_train_aug, cfg.samples_per_epoch, cfg.cnn_seeds, cfg.width = 3000, 2048, 2, 24
        cfg.batch_size = 128
        cfg.local_cache_dir = "./smoke_data_v4/vessel_local_cache"
        cfg.device = resolve_device(cfg)
    else:
        apply_profile(cfg, explicit)
    return cfg


def main() -> None:
    cfg = parse_args()
    set_seeds(cfg.seed)
    started = time.time()
    root = Path(cfg.root_path)
    if cfg.smoke_test:
        make_mock(root, cfg.seed)
    if not root.exists():
        raise FileNotFoundError(f"{root} not found (mount Google Drive first)")
    final = root / "vessel_outputs_v4"
    on_drive = str(root).startswith("/content/drive")
    if cfg.out_dir:
        out = final = Path(cfg.out_dir)
    else:                           # in Colab train on local disk, copy to Drive at the end
        out = Path("/content/vessel_outputs_v4") if on_drive else final
    backup = Path(cfg.backup_dir) if cfg.backup_dir else root / "vessel_backup_v4"
    (out / "models").mkdir(parents=True, exist_ok=True)
    plot = Plotter(out, cfg.show_plots)
    store = Store(out, backup)

    sa = root / cfg.sa_dir_name
    sample_path = find_file(root, ["sample_submission.csv", "SampleSubmission.csv"],
                            sa / "sample_submission.csv")
    test_path = find_file(root, ["Test.csv"], sa / "Test.csv")
    test_ids = test_x = None
    if test_path is not None:
        test_ids, test_x = load_test(test_path)
    else:
        log.warning("Test.csv not found under %s: no submission will be written", root)

    if cfg.mode == "infer":
        if test_x is None:
            raise FileNotFoundError("infer mode needs Test.csv")
        source = out if (out / "models" / "ensemble.joblib").exists() else final
        ens = Ensemble.load(source, cfg)
        write_submission(ens, test_ids, test_x, sample_path, out, plot, "_infer")
        return

    if cfg.full_inventory:
        inventory(root, out)
    bg, info = load_backgrounds(cfg, root)
    refs, ref_groups, provenance = load_references(cfg, root)
    masks = None
    if cfg.match_test_bands and test_x is not None:
        log.warning("match_test_bands: Test.csv missingness patterns are used in training")
        masks = np.isfinite(test_x)
    X, y, split, meta, bg_split, aug, mixer = synthesise(bg, info, refs, ref_groups, cfg, masks)
    force_cleanup("synthesis")
    verify_data_splits(np.concatenate([X, aug[0]]),
                       pd.concat([meta, aug[2]], ignore_index=True), out, len(aug[1]))
    eda_plots(plot, bg, info, y, split, meta, test_x)
    ens, energy = fit_all(X, y, split, meta, bg, bg_split, aug, mixer, cfg, out, plot, store)
    force_cleanup("training")

    if test_x is not None:
        write_submission(ens, test_ids, test_x, sample_path, out, plot)   # first, then extras
        check_domain_relevance(ens, aug[0], test_x, out, cfg.seed)
    del X
    pressure_maps(ens, energy, bg, info, bg_split, cfg, root, out, plot)

    manifest = {"config": asdict(cfg), "reference_provenance": provenance,
                "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "torch": getattr(torch, "__version__", None),
                "minutes": round((time.time() - started) / 60, 1)}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    if final != out:
        try:
            shutil.copytree(out, final, dirs_exist_ok=True)
            log.info("outputs copied to %s", final)
        except (OSError, shutil.Error) as exc:
            log.warning("copy to Drive failed (%s). Remount, then copy %s yourself.", exc, out)
    log.info("done in %.0f min. outputs in %s | references: %s", (time.time() - started) / 60,
             out, provenance)


if __name__ == "__main__":
    main()
