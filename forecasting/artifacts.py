"""Paths for flat run artifacts, with read support for existing run folders."""
from pathlib import Path
import numpy as np


def artifact(prefix, name):
    prefix = Path(prefix)
    return prefix.with_name(f'{prefix.name}_{name}')


def read_artifact(run, name):
    run = Path(run)
    return run / name if run.is_dir() else artifact(run, name)


def load_years(cache, years):
    cache = Path(cache)
    if cache.is_dir():
        return [np.load(cache / f'{year}.npy') for year in years]
    with np.load(cache) as archive:
        return [archive[str(year)] for year in years]
