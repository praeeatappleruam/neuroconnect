"""COBRE dataset loading and phenotype cleaning.

`fetch_cobre` was removed from nilearn 0.10+, so we re-implement the fetch
directly from the original figshare release ("COBRE preprocessed with NIAK
0.17 - lightweight release", DOI 10.6084/m9.figshare.4197885). The API
mirrors the old nilearn Bunch: `.func`, `.confounds`, `.phenotypic`.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

FIGSHARE_ARTICLE_ID = 4197885
FIGSHARE_API = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"


def _default_cache_dir() -> Path:
    return Path(os.path.expanduser("~/nilearn_data/cobre"))


def _fetch_file_list() -> list[dict]:
    with urllib.request.urlopen(FIGSHARE_API, timeout=30) as r:
        meta = json.loads(r.read())
    return meta["files"]


def _download(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "neuroconnect-sz/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            out.write(buf)
    tmp.rename(dest)


def fetch_cobre_dataset(
    n_subjects: int | None = None,
    data_dir: str | os.PathLike | None = None,
    max_workers: int = 8,
    verbose: bool = True,
) -> SimpleNamespace:
    """Download and cache the COBRE NIAK lightweight release from figshare.

    Returns an object with:
      - func:        list of paths to preprocessed 4D NIfTI files
      - confounds:   list of paths to per-subject confounds TSVs
      - phenotypic:  pandas DataFrame (columns include 'subject_type', 'age', 'sex')
      - description: short string
    """
    cache = Path(data_dir) if data_dir else _default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "figshare_files.json"

    if manifest_path.exists():
        files = json.loads(manifest_path.read_text())
    else:
        if verbose:
            print(f"fetching figshare manifest for article {FIGSHARE_ARTICLE_ID}...")
        files = _fetch_file_list()
        manifest_path.write_text(json.dumps(files))

    by_name = {f["name"]: f for f in files}

    # Always need phenotype + keys
    essentials = [
        "phenotypic_data.tsv.gz",
        "keys_phenotypic_data.json",
        "keys_confounds.json",
        "list_files.json",
    ]
    to_download: list[tuple[str, Path]] = []
    for name in essentials:
        if name in by_name:
            dest = cache / name
            if not dest.exists():
                to_download.append((by_name[name]["download_url"], dest))

    # Subject list
    subject_ids = sorted(
        int(n.split("_")[1].split(".")[0])
        for n in by_name
        if n.startswith("fmri_") and n.endswith(".nii.gz")
    )
    if n_subjects is not None:
        subject_ids = subject_ids[:n_subjects]

    for sid in subject_ids:
        nii = f"fmri_{sid:07d}.nii.gz"
        tsv = f"fmri_{sid:07d}.tsv.gz"
        for fname in (nii, tsv):
            if fname in by_name:
                dest = cache / fname
                if not dest.exists():
                    to_download.append((by_name[fname]["download_url"], dest))

    if to_download:
        if verbose:
            total_mb = sum(by_name[p.name]["size"] for _, p in to_download) / 1e6
            print(f"downloading {len(to_download)} files (~{total_mb:.0f} MB) to {cache}")
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_download, url, dest): dest for url, dest in to_download}
            done = 0
            for fut in as_completed(futures):
                dest = futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    print(f"  FAILED {dest.name}: {type(e).__name__}: {e}")
                    continue
                done += 1
                if verbose and done % 20 == 0:
                    print(f"  {done}/{len(to_download)} files")
        if verbose:
            print(f"  {done}/{len(to_download)} files (done)")

    # Decompress phenotype TSV
    pheno_gz = cache / "phenotypic_data.tsv.gz"
    pheno_tsv = cache / "phenotypic_data.tsv"
    if not pheno_tsv.exists() and pheno_gz.exists():
        with gzip.open(pheno_gz, "rb") as fin, open(pheno_tsv, "wb") as fout:
            shutil.copyfileobj(fin, fout)

    pheno = pd.read_csv(pheno_tsv, sep="\t")
    # figshare uses 'ID' or 'Subject' - normalize
    id_col = next((c for c in pheno.columns if c.lower() in {"id", "subject", "current_id"}), pheno.columns[0])
    pheno = pheno.rename(columns={id_col: "current_id"})

    func_paths: list[str] = []
    confound_paths: list[str] = []
    keep_rows: list[int] = []
    for idx, row in pheno.iterrows():
        sid = int(row["current_id"])
        nii = cache / f"fmri_{sid:07d}.nii.gz"
        tsv = cache / f"fmri_{sid:07d}.tsv.gz"
        if nii.exists():
            func_paths.append(str(nii))
            confound_paths.append(str(tsv) if tsv.exists() else None)
            keep_rows.append(idx)
    pheno = pheno.loc[keep_rows].reset_index(drop=True)

    return SimpleNamespace(
        func=func_paths,
        confounds=confound_paths,
        phenotypic=pheno,
        description="COBRE NIAK 0.17 lightweight preprocessed release (via figshare 4197885)",
    )


def build_phenotype_frame(dataset) -> pd.DataFrame:
    """Return a tidy DataFrame with binary `y` (1=SZ, 0=HC) aligned to file paths."""
    pheno = dataset.phenotypic.copy()
    pheno["func_path"] = list(dataset.func)
    pheno["confounds_path"] = list(dataset.confounds)

    # COBRE uses 'Subject Type' or 'subject_type': 'Patient' or 'Control'
    dx_col = None
    for c in pheno.columns:
        if c.lower().replace(" ", "_") in {"subject_type", "dx_group", "diagnosis", "group"}:
            dx_col = c
            break
    if dx_col is None:
        raise KeyError(f"Could not find diagnosis column in phenotype: {list(pheno.columns)}")

    dx = pheno[dx_col].astype(str).str.strip().str.lower()
    mask = dx.isin({"patient", "control"})
    pheno = pheno.loc[mask].copy()
    pheno["y"] = (dx[mask] == "patient").astype(int).values
    return pheno.reset_index(drop=True)


def class_balance(pheno: pd.DataFrame) -> dict:
    counts = pheno["y"].value_counts().to_dict()
    return {"control": int(counts.get(0, 0)), "schizophrenia": int(counts.get(1, 0))}
