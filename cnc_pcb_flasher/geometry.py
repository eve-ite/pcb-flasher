from __future__ import annotations

import json
import itertools
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from config import Point


@dataclass(frozen=True)
class RigidTransform:
    theta_rad: float
    tx_mm: float
    ty_mm: float

    @property
    def theta_deg(self) -> float:
        return math.degrees(self.theta_rad)

    def apply(self, point: Point) -> Point:
        cosine = math.cos(self.theta_rad)
        sine = math.sin(self.theta_rad)
        x, y = point
        return (
            cosine * x - sine * y + self.tx_mm,
            sine * x + cosine * y + self.ty_mm,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "theta_rad": self.theta_rad,
            "theta_deg": self.theta_deg,
            "tx_mm": self.tx_mm,
            "ty_mm": self.ty_mm,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, float]) -> RigidTransform:
        return cls(
            theta_rad=float(raw["theta_rad"]),
            tx_mm=float(raw["tx_mm"]),
            ty_mm=float(raw["ty_mm"]),
        )


@dataclass(frozen=True)
class PointResidual:
    board_id: str
    nominal_mm: Point
    measured_mm: Point
    predicted_mm: Point
    error_mm: float
    inlier: bool


@dataclass(frozen=True)
class CalibrationResult:
    sheet: str
    transform: RigidTransform
    residuals: tuple[PointResidual, ...]

    @property
    def rms_error_mm(self) -> float:
        errors = [item.error_mm for item in self.residuals if item.inlier]
        return math.sqrt(sum(error * error for error in errors) / len(errors)) if errors else math.inf

    @property
    def max_error_mm(self) -> float:
        errors = [item.error_mm for item in self.residuals if item.inlier]
        return max(errors, default=math.inf)

    def save(self, path: str | Path) -> None:
        output = {
            "version": 1,
            "sheet": self.sheet,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "transform": self.transform.to_dict(),
            "rms_error_mm": self.rms_error_mm,
            "max_error_mm": self.max_error_mm,
            "residuals": [
                {
                    "board_id": item.board_id,
                    "nominal_mm": list(item.nominal_mm),
                    "measured_mm": list(item.measured_mm),
                    "predicted_mm": list(item.predicted_mm),
                    "error_mm": item.error_mm,
                    "inlier": item.inlier,
                }
                for item in self.residuals
            ],
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)


def load_transform(path: str | Path) -> RigidTransform:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return RigidTransform.from_dict(raw["transform"])


def _fit_once(nominal: np.ndarray, measured: np.ndarray) -> RigidTransform:
    nominal_center = nominal.mean(axis=0)
    measured_center = measured.mean(axis=0)
    centered_nominal = nominal - nominal_center
    centered_measured = measured - measured_center
    covariance = centered_nominal.T @ centered_measured
    left, _, right_transposed = np.linalg.svd(covariance)
    rotation = right_transposed.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_transposed[-1, :] *= -1
        rotation = right_transposed.T @ left.T
    translation = measured_center - rotation @ nominal_center
    theta = math.atan2(rotation[1, 0], rotation[0, 0])
    return RigidTransform(theta_rad=theta, tx_mm=float(translation[0]), ty_mm=float(translation[1]))


def fit_rigid_transform(
    sheet: str,
    pairs: Iterable[tuple[str, Point, Point]],
    outlier_threshold_mm: float,
    minimum_points: int = 3,
    max_refit_iterations: int = 3,
) -> CalibrationResult:
    observations = list(pairs)
    if len(observations) < minimum_points:
        raise ValueError(f"Need at least {minimum_points} successful points; received {len(observations)}")

    nominal = np.asarray([item[1] for item in observations], dtype=np.float64)
    measured = np.asarray([item[2] for item in observations], dtype=np.float64)
    candidate_masks: list[tuple[int, float, np.ndarray]] = []
    all_transform = _fit_once(nominal, measured)
    all_predicted = np.asarray([all_transform.apply((float(x), float(y))) for x, y in nominal])
    all_errors = np.linalg.norm(all_predicted - measured, axis=1)
    all_mask = all_errors <= outlier_threshold_mm
    candidate_masks.append((int(all_mask.sum()), float(all_errors[all_mask].mean()) if all_mask.any() else math.inf, all_mask))

    # Two points seed outlier consensus only. The returned transform is always
    # refit by least squares over every point in the winning consensus set.
    for first, second in itertools.combinations(range(len(observations)), 2):
        if np.linalg.norm(nominal[first] - nominal[second]) < 1e-9:
            continue
        candidate = _fit_once(nominal[[first, second]], measured[[first, second]])
        predicted = np.asarray([candidate.apply((float(x), float(y))) for x, y in nominal])
        errors = np.linalg.norm(predicted - measured, axis=1)
        mask = errors <= outlier_threshold_mm
        count = int(mask.sum())
        mean_error = float(errors[mask].mean()) if count else math.inf
        candidate_masks.append((count, mean_error, mask))

    best_count, _, inliers = max(candidate_masks, key=lambda item: (item[0], -item[1]))
    if best_count < minimum_points:
        raise ValueError(
            f"Only {best_count} points agree within the {outlier_threshold_mm:.4f} mm residual threshold"
        )

    transform = _fit_once(nominal[inliers], measured[inliers])
    for _ in range(max_refit_iterations):
        predicted = np.asarray([transform.apply((float(x), float(y))) for x, y in nominal])
        errors = np.linalg.norm(predicted - measured, axis=1)
        next_inliers = errors <= outlier_threshold_mm
        if np.array_equal(next_inliers, inliers):
            break
        if int(next_inliers.sum()) < minimum_points:
            raise ValueError("Outlier rejection left too few calibration points")
        inliers = next_inliers
        transform = _fit_once(nominal[inliers], measured[inliers])

    transform = _fit_once(nominal[inliers], measured[inliers])
    predicted = np.asarray([transform.apply((float(x), float(y))) for x, y in nominal])
    errors = np.linalg.norm(predicted - measured, axis=1)
    residuals = tuple(
        PointResidual(
            board_id=board_id,
            nominal_mm=(float(nominal[index, 0]), float(nominal[index, 1])),
            measured_mm=(float(measured[index, 0]), float(measured[index, 1])),
            predicted_mm=(float(predicted[index, 0]), float(predicted[index, 1])),
            error_mm=float(errors[index]),
            inlier=bool(inliers[index]),
        )
        for index, (board_id, _, _) in enumerate(observations)
    )
    return CalibrationResult(sheet=sheet.upper(), transform=transform, residuals=residuals)
