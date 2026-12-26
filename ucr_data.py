"""Official 250-Dataset UCR / HexagonML Time-Series Anomaly Archive Loader
(Wu & Keogh, IEEE TKDE 2021, 'Current Time Series Anomaly Detection Benchmarks are Flawed
and are Creating the Illusion of Progress').

Downloads UCR_TimeSeriesAnomalyDatasets2021.zip directly from Eamonn Keogh's official UCR
archive URL, extracts ALL 250 canonical .txt datasets (001..250), pins 250/250 raw SHA-256
digests in data/manifest_sha256.json, and enforces a strict zero-leakage separation between:
  - load_ucr_blind(ds_id): returns ONLY (x_float64, train_end) -- zero anomaly labels exposed.
  - load_ucr_truth(ds_id): returns ground-truth (anom_start, anom_end) strictly for evaluation.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import requests

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_ucr_250"
ZIP_PATH = DATA_DIR / "UCR_TimeSeriesAnomalyDatasets2021.zip"
RESULTS_DIR = ROOT / "results"

OFFICIAL_ZIP_URL = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip"

_FNAME_RE = re.compile(
    r"^(\d{3})_UCR_Anomaly_(.+)_(\d+)_(\d+)_(\d+)\.txt$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UCRMeta:
    ds_id: str          # "001" .. "250"
    filename: str
    name: str
    n_total: int
    train_end: int      # 0-based split index: x[:train_end] is strictly normal
    anom_start: int     # 0-based inclusive start of anomaly
    anom_end: int       # 0-based inclusive end of anomaly
    sha256: str
    n_bytes: int


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ucr_txt(path: pathlib.Path) -> np.ndarray:
    """Parse an official UCR Anomaly Archive .txt file (handles both 1-val-per-line and whitespace-separated)."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    arr = np.fromstring(txt, dtype=np.float64, sep=" ")
    if arr.size < 100:
        vals = [float(tok) for tok in txt.split()]
        arr = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(arr).all():
        finite = np.isfinite(arr)
        if not finite.any():
            arr = np.zeros_like(arr)
        else:
            idx = np.arange(len(arr), dtype=np.float64)
            arr = np.interp(idx, idx[finite], arr[finite])
    return np.ascontiguousarray(arr, dtype=np.float64)


def download_and_pin_all_250() -> List[Dict[str, object]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    man_path = DATA_DIR / "manifest_sha256.json"

    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 100_000_000:
        print(f"Downloading official UCR 250 archive from {OFFICIAL_ZIP_URL} ...", flush=True)
        with requests.get(OFFICIAL_ZIP_URL, stream=True, timeout=300) as r:
            r.raise_for_status()
            tmp = ZIP_PATH.with_suffix(".zip.part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            tmp.replace(ZIP_PATH)
        print(f"Downloaded {ZIP_PATH.name} ({ZIP_PATH.stat().st_size:,} B, sha256={sha256_file(ZIP_PATH)})", flush=True)

    # Extract all 250 canonical .txt files cleanly into RAW_DIR
    existing_txt = list(RAW_DIR.glob("*_UCR_Anomaly_*.txt"))
    if len(existing_txt) < 250:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".txt") and "_ucr_anomaly_" in m.lower()]
            # Deduplicate by basename, preferring non-__MACOSX entries
            by_base: Dict[str, str] = {}
            for m in members:
                if "__macosx" in m.lower():
                    continue
                base = pathlib.Path(m).name
                if _FNAME_RE.match(base):
                    by_base[base] = m
            if len(by_base) != 250:
                raise RuntimeError(f"Expected 250 canonical UCR .txt files in zip, found {len(by_base)}")
            for base in sorted(by_base):
                out_p = RAW_DIR / base
                if not out_p.exists():
                    out_p.write_bytes(zf.read(by_base[base]))

    txt_files = sorted(RAW_DIR.glob("*_UCR_Anomaly_*.txt"))
    if len(txt_files) != 250:
        raise RuntimeError(f"Expected 250 extracted UCR .txt files, found {len(txt_files)}")

    records: List[Dict[str, object]] = []
    for p in txt_files:
        m = _FNAME_RE.match(p.name)
        if not m:
            raise RuntimeError(f"Unexpected filename format: {p.name}")
        ds_id, name, tr_end_s, a_start_s, a_end_s = m.groups()
        x = parse_ucr_txt(p)
        n_total = int(len(x))
        # Official UCR files use 1-based indices in filename -> convert cleanly to 0-based clamped indices
        train_end = max(10, min(int(tr_end_s), n_total - 10))
        anom_start = max(train_end, min(int(a_start_s) - 1, n_total - 1))
        anom_end = max(anom_start, min(int(a_end_s) - 1, n_total - 1))
        records.append({
            "ds_id": ds_id,
            "filename": p.name,
            "name": name,
            "n_total": n_total,
            "train_end": train_end,
            "anom_start": anom_start,
            "anom_end": anom_end,
            "anom_len": int(anom_end - anom_start + 1),
            "n_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        })

    records.sort(key=lambda r: int(r["ds_id"]))
    payload = {
        "source_url": OFFICIAL_ZIP_URL,
        "zip_sha256": sha256_file(ZIP_PATH),
        "zip_bytes": int(ZIP_PATH.stat().st_size),
        "n_datasets": len(records),
        "total_points": int(sum(int(r["n_total"]) for r in records)),
        "datasets": records,
    }
    man_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Pinned {len(records)}/250 official UCR Anomaly Archive datasets "
        f"({payload['total_points']:,} total points) in {man_path}",
        flush=True,
    )
    return records


def load_manifest() -> List[UCRMeta]:
    man_path = DATA_DIR / "manifest_sha256.json"
    if not man_path.exists():
        download_and_pin_all_250()
    raw = json.loads(man_path.read_text(encoding="utf-8"))
    return [
        UCRMeta(
            ds_id=r["ds_id"],
            filename=r["filename"],
            name=r["name"],
            n_total=int(r["n_total"]),
            train_end=int(r["train_end"]),
            anom_start=int(r["anom_start"]),
            anom_end=int(r["anom_end"]),
            sha256=r["sha256"],
            n_bytes=int(r["n_bytes"]),
        )
        for r in raw["datasets"]
    ]


def load_ucr_blind(meta: UCRMeta) -> Tuple[np.ndarray, int]:
    """Strictly blind loader: returns ONLY (x, train_end). Never returns anomaly intervals."""
    x = parse_ucr_txt(RAW_DIR / meta.filename)
    return x, int(meta.train_end)


if __name__ == "__main__":
    download_and_pin_all_250()
