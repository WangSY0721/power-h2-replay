"""Compare PowerH2Replay forecast archives using NumPy and the standard library."""

import argparse
import json
from pathlib import Path

import numpy as np


CHANNELS = ("solar_DE", "solar_NO", "wind_DE", "wind_NO")
SINGLE_SUFFIX = "_single_test_forecasts.npz"


def latest_pair(root):
    for folder in (root / "results", root):
        single = folder / "single_test_forecasts.npz"
        multiscale = folder / "multiscale_test_forecasts.npz"
        if single.is_file() and multiscale.is_file():
            return single, multiscale
    candidates = []
    for folder in (root / "results", root):
        for single in folder.glob(f"*{SINGLE_SUFFIX}"):
            job = single.name[:-len(SINGLE_SUFFIX)]
            multiscale = folder / f"{job}_multiscale_test_forecasts.npz"
            if job.isascii() and job.isdecimal() and multiscale.is_file():
                candidates.append((int(job), single, multiscale))
    latest = max(candidates, key=lambda pair: pair[0], default=None)
    return latest[1:] if latest else None


def load_forecast(path):
    keys = ("prediction", "truth", "persistence", "quantiles", "years", "series", "origin")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in keys}
        for key in ("validation_stride", "validation_first_origin"):
            if key in archive:
                data[key] = int(archive[key].item())
    truth, pred, levels = data["truth"], data["prediction"], data["quantiles"]
    if (truth.ndim != 3 or truth.shape[2] != len(CHANNELS)
            or pred.shape != (*truth.shape, len(levels))
            or data["persistence"].shape != truth.shape
            or data["series"].shape != (len(truth),)
            or data["origin"].shape != (len(truth),)):
        raise ValueError(f"{path}: incompatible forecast dimensions")
    if (not np.all(np.diff(levels) > 0) or np.any((levels <= 0) | (levels >= 1))
            or not all(np.isfinite(data[key]).all() for key in keys)):
        raise ValueError(f"{path}: invalid quantiles or nonfinite input")
    if np.any((data["series"] < 0) | (data["series"] >= len(data["years"]))):
        raise ValueError(f"{path}: invalid series index")
    return data


def scores(truth, pred, persistence, levels):
    if not truth.size:
        return {"n_values": 0}
    median = int(np.flatnonzero(np.isclose(levels, 0.5)).item())
    error = truth[..., None] - pred
    axes = tuple(range(truth.ndim))
    mae = float(np.abs(error[..., median]).mean())
    baseline = float(np.abs(truth - persistence).mean())
    return {
        "n_values": int(truth.size),
        "mae": mae,
        "persistence_mae": baseline,
        "mae_skill_vs_persistence_percent": 100 * (1 - mae / baseline) if baseline else None,
        "median_bias_pred_minus_observed": float(-error[..., median].mean()),
        "pinball": float(np.maximum(levels * error, (levels - 1) * error).mean()),
        "observed_below_quantile": (error < 0).mean(axis=axes).tolist(),
        "observed_at_or_below_quantile": (error <= 0).mean(axis=axes).tolist(),
        "interval_coverage": float(((error[..., 0] >= 0) & (error[..., -1] <= 0)).mean()),
    }


def analyze(data, selected):
    truth, pred, baseline = (data[key][selected] for key in ("truth", "prediction", "persistence"))
    years, origins = (data[key][selected] for key in ("series", "origin"))
    levels = data["quantiles"]

    def row_stats(rows):
        return scores(truth[rows], pred[rows], baseline[rows], levels)

    by_channel = {}
    for i, name in enumerate(CHANNELS):
        target, forecast, reference = truth[..., i], pred[..., i, :], baseline[..., i]
        by_channel[name] = scores(target, forecast, reference, levels)
        if name.startswith("solar"):
            # Observed zero includes night and any daytime zero; no daylight metadata.
            positive = target > 0
            for label, mask in (("observed_positive", positive), ("observed_zero", ~positive)):
                by_channel[name][label] = scores(target[mask], forecast[mask], reference[mask], levels)
    return {
        "n_origins": int(len(origins)),
        "overall": scores(truth, pred, baseline, levels),
        "by_year": {str(year): row_stats(years == i) for i, year in enumerate(data["years"])},
        "by_channel": by_channel,
        "by_lead_hours": {
            str(lead + 1): scores(truth[:, lead], pred[:, lead], baseline[:, lead], levels)
            for lead in range(truth.shape[1])
        },
        "by_origin_hour": {
            str(hour): row_stats(origins % 24 == hour) for hour in sorted(set(origins % 24))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single", nargs="?", help="Single-scale test forecast NPZ")
    parser.add_argument("multiscale", nargs="?", help="Multiscale test forecast NPZ")
    parser.add_argument("--stride", type=int, help="Override validation origin stride")
    parser.add_argument("--context", type=int, help="Override first valid validation origin")
    args = parser.parse_args()
    if bool(args.single) != bool(args.multiscale):
        parser.error("Provide both forecast paths or neither")
    output = None
    if args.single:
        paths = (args.single, args.multiscale)
    else:
        root = Path(__file__).resolve().parent
        pair = latest_pair(root)
        if pair is None:
            parser.error("No paired test forecast NPZ files in results/ or the project root")
        paths = pair
        output = root / "results" / "forecast_diagnostics.json"
    forecasts = dict(zip(("single", "multiscale"), map(load_forecast, paths)))
    if output is not None and paths[0].name == "single_test_forecasts.npz":
        level = paths[0].with_name("single_level_test_forecasts.npz")
        if level.is_file():
            forecasts["single_level"] = load_forecast(level)
    single = forecasts["single"]
    for key in ("truth", "persistence", "quantiles", "years", "series", "origin"):
        for name, data in forecasts.items():
            if name != "single" and not np.array_equal(single[key], data[key]):
                parser.error(f"single and {name} do not share identical {key}; direct comparison is invalid")

    def validation_setting(key, override, legacy_default):
        if override is not None:
            return override
        values = [data.get(key, legacy_default) for data in forecasts.values()]
        if any(value != values[0] for value in values[1:]):
            parser.error(f"The forecasts report different {key}")
        return values[0]

    stride = validation_setting("validation_stride", args.stride, 24)
    context = validation_setting("validation_first_origin", args.context, 168)
    if stride < 1 or context < 0:
        parser.error("--stride must be positive and --context nonnegative")
    origins = single["origin"]
    aligned = (origins >= context) & ((origins - context) % stride == 0)
    if not aligned.any():
        parser.error("No test origins match the requested validation cadence")
    report = {
        "quantiles": single["quantiles"].tolist(),
        "validation_stride": stride,
        "validation_first_origin": context,
        "note": "Aligned results use test years sampled at the validation cadence.",
        "models": {},
    }
    for name, data in forecasts.items():
        full = analyze(data, np.ones(len(origins), dtype=bool))
        report["models"][name] = {
            "all_test_origins": full,
            "validation_cadence_test_origins": full if aligned.all() else analyze(data, aligned),
        }
    payload = json.dumps(report, indent=2, allow_nan=False)
    if output is None:
        print(payload)
    else:
        output.parent.mkdir(exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
