from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ZHomingConfig:
    fast_feed_mm_min: float = 300.0
    slow_feed_mm_min: float = 40.0
    max_fast_travel_mm: float = 205.0
    backoff_mm: float = 2.0
    slow_travel_mm: float = 4.0
    final_pull_off_mm: float = 1.0


class ZHomingDriver(Protocol):
    def z_limit_active(self) -> bool: ...

    def approach_z_limit(self, distance_mm: float, feed_mm_min: float, label: str) -> None: ...

    def move_relative_z(self, distance_mm: float, feed_mm_min: float, label: str) -> None: ...

    def set_work_z_zero(self) -> None: ...

    def log_homing(self, message: str) -> None: ...


def home_z(driver: ZHomingDriver, config: ZHomingConfig = ZHomingConfig()) -> None:
    """Home upward using one fast contact and two slow repeat contacts."""
    driver.log_homing("Z HOME: starting three-contact upward homing")

    if driver.z_limit_active():
        driver.log_homing("Z HOME: switch starts active; pulling off")
        driver.move_relative_z(-config.backoff_mm, config.fast_feed_mm_min, "initial pull-off")
        if driver.z_limit_active():
            raise RuntimeError("Z limit stayed active after initial pull-off")

    driver.approach_z_limit(config.max_fast_travel_mm, config.fast_feed_mm_min, "fast seek")
    driver.move_relative_z(-config.backoff_mm, config.fast_feed_mm_min, "fast-seek pull-off")

    driver.approach_z_limit(config.slow_travel_mm, config.slow_feed_mm_min, "slow locate 1/2")
    driver.move_relative_z(-config.backoff_mm, config.fast_feed_mm_min, "slow-locate pull-off")

    driver.approach_z_limit(config.slow_travel_mm, config.slow_feed_mm_min, "slow locate 2/2")
    driver.set_work_z_zero()
    driver.log_homing("Z HOME: trigger point recorded as work Z zero")
    driver.move_relative_z(-config.final_pull_off_mm, config.fast_feed_mm_min, "final pull-off")
    driver.log_homing("Z HOME COMPLETE: switch released; trigger point remains Z=0")
