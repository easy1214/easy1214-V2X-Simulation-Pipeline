"""Incoherent power-delay metrics for the Sionna RT 1.2.2 tensor layouts."""

from dataclasses import dataclass
import math

import numpy as np


FREQUENCY_HZ = 5_900_000_000.0
C_M_S = 299_792_458.0


class InvalidChannelInput(ValueError):
    """Malformed channel tensors, positions or parameters."""


@dataclass(frozen=True)
class PathMetric:
    index: int
    delay_s: float
    gain: float


@dataclass(frozen=True)
class ChannelMetrics:
    status: str
    paths: tuple[PathMetric, ...]
    total_gain: float
    pathloss_db: float | None = None
    strongest_gain: float | None = None
    strongest_gain_db: float | None = None
    earliest_delay_s: float | None = None
    mean_delay_s: float | None = None
    rms_delay_spread_s: float | None = None

    @property
    def num_paths(self) -> int:
        return len(self.paths)


def power_gain_db(gain: float) -> float:
    if not math.isfinite(gain) or gain <= 0:
        raise InvalidChannelInput("A dB gain requires a finite, positive linear power ratio")
    return 10 * math.log10(gain)


def antenna_distance(tx, rx) -> float:
    try:
        positions = np.asarray([tx, rx], dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as error:
        raise InvalidChannelInput("Antenna positions must be two finite XYZ points in metres") from error
    if positions.shape != (2, 3) or not np.isfinite(positions).all():
        raise InvalidChannelInput("Antenna positions must be two finite XYZ points in metres")
    distance = math.dist(*positions)
    if not math.isfinite(distance) or distance <= 0:
        raise InvalidChannelInput("Antennas must have finite, nonzero separation")
    return distance


def free_space_pathloss_db(distance_m: float, frequency_hz: float = FREQUENCY_HZ) -> float:
    if not all(math.isfinite(x) and x > 0 for x in (distance_m, frequency_hz)):
        raise InvalidChannelInput("Distance and frequency must be finite and positive")
    return 20 * (math.log10(4 * math.pi) + math.log10(distance_m)
                 + math.log10(frequency_hz) - math.log10(C_M_S))


def path_metrics(real, imag, delay_s, valid) -> ChannelMetrics:
    """Summarize one link. Masked padding is ignored regardless of its values."""
    real, imag, delay_s = (np.asarray(x) for x in (real, imag, delay_s))
    valid = np.asarray(valid)
    if real.ndim != 1 or any(x.shape != real.shape for x in (imag, delay_s, valid)):
        raise InvalidChannelInput("Expected equally shaped 1D path arrays")
    if valid.dtype.kind != "b" or any(x.dtype.kind not in "fiu" for x in (real, imag, delay_s)):
        raise InvalidChannelInput("Expected a boolean mask and real numeric path components")
    indices = np.flatnonzero(valid)
    if not indices.size:
        return ChannelMetrics("no_paths", (), 0.0)

    r, i, tau = (x[valid].astype(np.float64) for x in (real, imag, delay_s))
    if not (np.isfinite(r).all() and np.isfinite(i).all() and np.isfinite(tau).all()) or np.any(tau < 0):
        raise InvalidChannelInput("A valid path has a nonfinite coefficient or nonphysical delay")
    with np.errstate(over="raise", invalid="raise"):
        gains = np.square(np.hypot(r, i))
    if np.any((gains == 0) & ((r != 0) | (i != 0))):
        raise FloatingPointError("A nonzero path gain underflowed float64")
    paths = tuple(PathMetric(int(p), float(t), float(g)) for p, t, g in zip(indices, tau, gains))
    earliest = float(np.min(tau))
    total = math.fsum(gains)
    if total == 0:
        return ChannelMetrics("zero_gain", paths, total, strongest_gain=0.0,
                              earliest_delay_s=earliest)

    # Work in relative delays to avoid subtracting two raw moments.
    # Normalize weights first so physical gains close to zero remain usable.
    weights = gains / total
    excess = tau - earliest
    mean_excess = math.fsum(weights * excess)
    scaled = np.sqrt(weights) * (excess - mean_excess)
    spread = math.hypot(*scaled)
    strongest = float(np.max(gains))
    return ChannelMetrics("ok", paths, total, -power_gain_db(total), strongest,
                          power_gain_db(strongest), earliest, earliest + mean_excess, spread)


def sionna_link_metrics(paths, *, rx_index: int = 0, tx_index: int = 0) -> ChannelMetrics:
    """Read raw, absolute-delay Paths for one SISO device pair.

    Multiple devices can be indexed separately. Multiport and dual-polarized
    arrays require an explicit port selection or a combining model.
    """
    coefficients = paths.a
    if not isinstance(coefficients, tuple) or len(coefficients) != 2:
        raise InvalidChannelInput("Expected Paths.a as (real, imag) in Sionna RT 1.2.2")
    real, imag = map(np.asarray, coefficients)
    delays, valid = np.asarray(paths.tau), np.asarray(paths.valid)
    if real.ndim != 5 or real.shape != imag.shape or real.shape[1] != 1 or real.shape[3] != 1:
        raise InvalidChannelInput("Expected matching coefficient tensors [rx, 1, tx, 1, path]")
    n_rx, _, n_tx, _, n_paths = real.shape
    shape = (n_rx, n_tx, n_paths) if paths.synthetic_array else real.shape
    if delays.shape != shape or valid.shape != shape:
        raise InvalidChannelInput(f"Expected matching delay and mask tensors {shape}")
    if not (0 <= rx_index < n_rx and 0 <= tx_index < n_tx):
        raise InvalidChannelInput("Link indices are out of range")
    coefficient_key = (rx_index, 0, tx_index, 0)
    delay_key = (rx_index, tx_index) if paths.synthetic_array else coefficient_key
    return path_metrics(real[coefficient_key], imag[coefficient_key], delays[delay_key], valid[delay_key])


def configure_siso_scene(scene, rt, frequency_hz=FREQUENCY_HZ) -> None:
    scene.frequency = frequency_hz
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")


def sionna_indirect_path_indices(paths, metrics, *, rx_index=0, tx_index=0) -> frozenset[int]:
    """Classify valid Paths slots by the presence of a non-NONE interaction."""
    if not metrics.paths:
        return frozenset()
    interactions = np.asarray(paths.interactions)
    if interactions.ndim != np.asarray(paths.tau).ndim + 1 or interactions.shape[1:] != paths.tau.shape:
        raise InvalidChannelInput("Unexpected Paths.interactions dimensions")
    key = (slice(None), rx_index, tx_index) if paths.synthetic_array else (slice(None), rx_index, 0, tx_index, 0)
    return frozenset(p.index for p in metrics.paths if np.any(interactions[key + (p.index,)]))
