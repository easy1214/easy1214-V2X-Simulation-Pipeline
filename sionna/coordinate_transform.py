"""Experimental, map-bound metric coordinate and antenna pose transforms."""

from dataclasses import dataclass
import subprocess

import numpy as np


def xyz_array(values, *, name="XYZ"):
    value = np.asarray(values, dtype=float)
    if value.ndim < 1 or value.shape[-1] != 3 or not np.isfinite(value).all():
        raise ValueError(f"{name} must have a final XYZ dimension and finite values")
    return value


def carla_rotation(pitch_yaw_roll_deg):
    """CARLA transform basis [forward, right, up], angles in degrees."""
    pitch, yaw, roll = np.moveaxis(
        np.radians(xyz_array(pitch_yaw_roll_deg)), -1, 0)
    cp, cy, cr = np.cos(pitch), np.cos(yaw), np.cos(roll)
    sp, sy, sr = np.sin(pitch), np.sin(yaw), np.sin(roll)
    forward = np.stack((cp*cy, cp*sy, sp), axis=-1)
    right = np.stack((cy*sp*sr-sy*cr, sy*sp*sr+cy*cr, -cp*sr), axis=-1)
    up = np.stack((-cy*sp*cr-sy*sr, -sy*sp*cr+cy*sr, cp*cr), axis=-1)
    return np.stack((forward, right, up), axis=-1)


def antenna_center(position, pitch_yaw_roll_deg, local_offset):
    basis = carla_rotation(pitch_yaw_roll_deg)
    return xyz_array(position) + np.einsum("...ij,...j->...i", basis, xyz_array(local_offset))


def unit(vector):
    n = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(n == 0) or not np.isfinite(n).all():
        raise ValueError("A direction must have nonzero finite norm")
    return vector / n


def proper_orientation(transform, position, angles):
    """Return a right-handed orientation preserving physical forward and up.

    The second vector is reconstructed, rather than treating a mirrored
    vehicle basis as a proper rotation. Use antenna_center for lever arms.
    """
    axes = carla_rotation(angles)
    forward = unit(transform.direction(position, axes[..., :, 0]))
    up = unit(transform.direction(position, axes[..., :, 2]))
    second = unit(np.cross(up, forward))
    return np.stack((forward, second, np.cross(forward, second)), axis=-1)


@dataclass(frozen=True)
class Similarity:
    basis: np.ndarray
    translation: np.ndarray
    scale: float = 1.0

    def __post_init__(self):
        a = np.array(self.basis, dtype=float, copy=True)
        b = xyz_array(self.translation).copy()
        if (a.shape != (3, 3) or b.shape != (3,) or not np.isfinite(a).all()
                or not np.allclose(a.T @ a, np.eye(3), atol=1e-10, rtol=0)
                or not np.isfinite(self.scale) or self.scale <= 0):
            raise ValueError("A similarity needs an orthogonal basis, finite translation and positive scale")
        a.flags.writeable = b.flags.writeable = False
        object.__setattr__(self, "basis", a)
        object.__setattr__(self, "translation", b)

    def forward(self, point):
        return self.direction(None, point) + self.translation

    def inverse(self, point):
        return ((xyz_array(point) - self.translation) @ self.basis) / self.scale

    def direction(self, _position, vector):
        return (xyz_array(vector) @ self.basis.T) * self.scale


class ProjectedMapTransform:
    """Source local-frame map → PROJ coordinate operation → export basis."""

    def __init__(self, source_frame, export_frame, proj_pipeline):
        self.source = source_frame
        self.export = export_frame
        self.pipeline = tuple(proj_pipeline)
        if not self.pipeline or self.pipeline[0] != "+proj=pipeline":
            raise ValueError("An explicit PROJ pipeline is required")

    def project(self, point, inverse=False):
        a = xyz_array(point)
        if not a.size:
            return a.copy()
        flat = a.reshape(-1, 3)
        stdin = "".join(f"{x:.15g} {y:.15g} {z:.15g} 0\n" for x, y, z in flat)
        args = ["cct", "-d", "12"]
        if inverse:
            args.append("-I")
        result = subprocess.run([*args, *self.pipeline], input=stdin, text=True,
                                capture_output=True, timeout=15, check=True)
        values = np.loadtxt(result.stdout.splitlines(), ndmin=2)
        if values.shape != (len(flat), 4):
            raise ValueError("Projection failed for at least one coordinate")
        return xyz_array(values[:, :3]).reshape(a.shape)

    def forward(self, point):
        return self.export.forward(self.project(self.source.forward(point)))

    def inverse(self, point):
        return self.source.inverse(self.project(self.export.inverse(point), inverse=True))

    def direction(self, position, vector):
        # Centered local derivative with 0.1 m samples along the direction.
        vector = xyz_array(vector)
        position = xyz_array(position)
        length = np.linalg.norm(vector, axis=-1, keepdims=True)
        step = vector * (.1 / np.where(length == 0, 1, length))
        a, b = np.broadcast_arrays(position - step, position + step)
        low, high = self.forward(np.stack((a, b)))
        return (high - low) * (length / .2)

    @classmethod
    def from_manifest(cls, metadata, *, osm_sha256, xodr_sha256, scene_sha256):
        supplied = {"osm": osm_sha256, "xodr": xodr_sha256, "scene": scene_sha256}
        if metadata.get("schema_version") != 1 or metadata.get("identities") != supplied:
            raise ValueError("Transform schema or map/scene identity mismatch")
        return cls(Similarity(**metadata["source_frame"]), Similarity(**metadata["export_frame"]),
                   metadata["proj_pipeline"])
