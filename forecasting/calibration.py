"""Validation-only marginal calibration and controlled dependence experiments."""

import numpy as np


DEPENDENCE_MODES = ("independent", "temporal", "cross_channel", "joint")


def forecast_location_scale(archive, source):
    if source == "persistence":
        point = archive["persistence"]
        return point, np.ones_like(point)
    prediction = archive["prediction"]
    median = archive["quantiles"].tolist().index(0.5)
    return prediction[..., median], np.maximum(prediction[..., -1] - prediction[..., 0], 0.02)


class ResidualCalibration:
    """Fit empirical errors by origin hour, lead and channel on validation data."""

    def __init__(self, validation, source, levels, min_hour_samples=32):
        location, scale = forecast_location_scale(validation, source)
        errors = (validation["truth"] - location) / scale
        if not len(errors) or not np.isfinite(errors).all():
            raise ValueError("Calibration needs finite, nonempty validation errors")
        self.templates = []
        self.quantiles = []
        origin_hours = validation["origin"] % 24
        pooled = np.quantile(errors, levels, axis=0)
        for hour in range(24):
            matched = errors[origin_hours == hour]
            use_hour = len(matched) >= min_hour_samples
            self.templates.append(matched if use_hour else errors)
            self.quantiles.append(np.quantile(matched, levels, axis=0) if use_hour else pooled)
        self.quantiles = np.asarray(self.quantiles)
        self.hour_sample_counts = np.bincount(origin_hours, minlength=24).tolist()
        self.pooled_hours = [hour for hour, count in enumerate(self.hour_sample_counts)
                             if count < min_hour_samples]

    def marginal_values(self, location, scale, origins):
        return np.clip(location[..., None, :, :] +
                       scale[..., None, :, :] * self.quantiles[np.asarray(origins) % 24], 0, 1)

    def paths(self, location, scale, origin, seed, mode):
        values = self.marginal_values(location, scale, origin)
        count, horizon, channels = values.shape
        rng = np.random.default_rng(np.random.SeedSequence([seed, origin]))
        pool = self.templates[origin % 24]
        template = pool[rng.integers(len(pool), size=count)]
        ranks = np.argsort(np.argsort(template, axis=0, kind="stable"), axis=0, kind="stable")
        if mode != "joint":
            # Permute scenario labels by block. Each column keeps its exact
            # set of sampled values, including ties at physical boundaries.
            groups = {"independent": (horizon, channels), "temporal": (1, channels),
                      "cross_channel": (horizon, 1)}
            shape = groups[mode]
            permutations = np.empty((count, *shape), dtype=int)
            for h, c in np.ndindex(shape):
                permutations[:, h, c] = rng.permutation(count)
            ranks = np.take_along_axis(ranks, np.broadcast_to(permutations, ranks.shape), axis=0)
        return np.take_along_axis(values, ranks, axis=0)
