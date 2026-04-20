"""Functional connectivity computation from resting-state fMRI."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from nilearn import datasets, maskers
from nilearn.connectome import ConnectivityMeasure


def get_msdl_atlas(data_dir: str | None = None):
    """MSDL probabilistic atlas: 39 functional regions spanning cortical networks."""
    return datasets.fetch_atlas_msdl(data_dir=data_dir)


def make_masker(atlas, standardize: str = "zscore_sample") -> maskers.NiftiMapsMasker:
    """NiftiMapsMasker that extracts one time series per probabilistic region."""
    return maskers.NiftiMapsMasker(
        maps_img=atlas.maps,
        standardize=standardize,
        memory="nilearn_cache",
        memory_level=1,
        verbose=0,
        detrend=True,
        high_pass=0.01,
        low_pass=0.1,
        t_r=2.0,
    )


def _load_confounds(path: str | None) -> np.ndarray | None:
    """Load a confound TSV (or TSV.gz) into a numeric ndarray for nilearn.

    nilearn's masker does not natively read .tsv.gz (tries utf-8 text read).
    We load with pandas, which auto-decompresses by extension.
    """
    if path is None:
        return None
    df = pd.read_csv(path, sep="\t", compression="infer")
    return df.select_dtypes(include=[np.number]).to_numpy()


def extract_time_series(
    func_paths: list[str],
    confound_paths: list[str] | None,
    masker: maskers.NiftiMapsMasker,
    verbose: bool = True,
) -> list[np.ndarray]:
    """Return list of (n_timepoints, n_regions) arrays, one per subject.

    The masker is fit once on the first valid subject; subsequent subjects use
    the same resampled atlas. This matters: naive fit_transform in a loop
    re-resamples the MSDL atlas to each subject's reference frame, which is
    the dominant cost.
    """
    out: list[np.ndarray] = []
    n = len(func_paths)
    fitted = False
    for i, fpath in enumerate(func_paths):
        conf_path = confound_paths[i] if confound_paths is not None else None
        try:
            conf = _load_confounds(conf_path)
            if not fitted:
                ts = masker.fit_transform(fpath, confounds=conf)
                fitted = True
            else:
                ts = masker.transform(fpath, confounds=conf)
            out.append(np.asarray(ts))
        except Exception as e:
            if verbose:
                print(f"  [skip {i+1}/{n}] {os.path.basename(fpath)}: {type(e).__name__}: {e}")
            out.append(None)
        if verbose and (i + 1) % 10 == 0:
            print(f"  extracted {i+1}/{n}")
    return out


def fisher_z(r: np.ndarray, clip: float = 0.999) -> np.ndarray:
    """Fisher-z transform with clipping to avoid inf at r=+/-1."""
    return np.arctanh(np.clip(r, -clip, clip))


def compute_fc_matrices(time_series: list[np.ndarray], kind: str = "correlation") -> np.ndarray:
    """Compute FC matrices from a list of time-series arrays.

    Returns (n_subjects, n_regions, n_regions). Drops NaN-producing subjects.
    """
    valid = [ts for ts in time_series if ts is not None and ts.shape[0] > 1]
    measure = ConnectivityMeasure(kind=kind, standardize=False)
    fc = measure.fit_transform(valid)
    return fc


def upper_triangle(fc: np.ndarray) -> np.ndarray:
    """Vectorize strict upper triangle of each FC matrix -> (n_subjects, n*(n-1)/2)."""
    n = fc.shape[1]
    idx = np.triu_indices(n, k=1)
    return np.stack([m[idx] for m in fc], axis=0)


def upper_triangle_indices(n_regions: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n_regions, k=1)


def feature_edge_names(region_labels: list[str]) -> list[str]:
    """Return list of 'RegionA -- RegionB' names aligned with upper_triangle output."""
    rows, cols = np.triu_indices(len(region_labels), k=1)
    return [f"{region_labels[i]} -- {region_labels[j]}" for i, j in zip(rows, cols)]
