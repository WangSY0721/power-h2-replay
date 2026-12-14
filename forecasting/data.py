"""Year-isolated windows; no window crosses a scenario-year boundary."""
from pathlib import Path
import json
import numpy as np
from torch.utils.data import Dataset
from electrohydrogen.data import _read_hourly
from .artifacts import load_years


def prepare(reference, destination):
    reference, destination = Path(reference), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    countries = ('Germany', 'Norway')
    sources = []
    payload = {}
    for year in range(2025, 2101, 5):
        arrays = []
        for stem in ('CFs', 'CFw', 'demand0'):
            a, source = _read_hourly(reference / 'data_风光' / f'{stem}_{year}.xlsx',
                                      countries, coded_headers=stem != 'demand0')
            if np.any(a < 0) or (stem != 'demand0' and np.any(a > 1)):
                raise ValueError(f'Invalid physical values: {stem} {year}')
            arrays.append(a.T)
            sources.append(source.to_dict())
        # solar DE/NO, wind DE/NO, load DE/NO; load is context only.
        payload[str(year)] = np.concatenate(arrays, axis=1).astype('float32')
    payload['manifest'] = np.array(json.dumps({
        'columns': ['solar_DE', 'solar_NO', 'wind_DE', 'wind_NO', 'load_DE', 'load_NO'],
        'sources': sources,
        'warning': 'Projected scenario years, not verified independent historical observations.'
    }, ensure_ascii=False))
    with destination.open('wb') as handle:
        np.savez_compressed(handle, **payload)


class Windows(Dataset):
    def __init__(self, directory, years, context, horizon, stride=1, limit=None):
        if context < 1 or horizon < 1 or stride < 1:
            raise ValueError('context, horizon and stride must be positive')
        self.context, self.horizon = context, horizon
        self.arrays = load_years(directory, years)
        self.index = [(i, t) for i, a in enumerate(self.arrays)
                      for t in range(context, len(a) - horizon + 1, stride)]
        if limit is not None:
            self.index = self.index[:limit]
        if not self.index:
            raise ValueError('Empty dataset')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        series, origin = self.index[i]
        a = self.arrays[series]
        x = a[origin-self.context:origin].copy()
        # Scale load by past-window mean only, never future-year statistics.
        x[:, 4:] /= np.maximum(x[:, 4:].mean(axis=0), 1)
        return x, a[origin:origin+self.horizon, :4].copy(), series, origin


def validate_splits(config):
    groups = [config[k] for k in ('train_years', 'val_years', 'test_years')]
    if any(not g or len(g) != len(set(g)) for g in groups):
        raise ValueError('Nonempty unique year lists required')
    if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i)):
        raise ValueError('Train/validation/test years overlap')
