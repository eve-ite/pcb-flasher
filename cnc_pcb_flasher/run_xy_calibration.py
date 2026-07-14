from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from aruco_xy import (
    average_observations,
    calibrate_camera_motion,
    center_both_markers,
    save_xy_calibration,
)
from config import load_config
from grbl import GrblController
from vision import CameraDevice


ROOT = Path(__file__).resolve().parent
REPORT_PATH = Path("/tmp/cnc_xy_calibration_report.json")


def main() -> int:
    config = load_config(ROOT / "config.json")
    cnc = GrblController(config.cnc, lambda message: print(message, flush=True))
    camera = CameraDevice(config.camera)
    try:
        cnc.connect()
        camera.connect()
        _, initial = average_observations(camera, 12)
        print(f"INITIAL_MARKERS {sorted(initial)}", flush=True)
        if not {1, 2}.issubset(initial):
            raise RuntimeError("Both marker IDs 1 and 2 must be visible before physical calibration")

        motion = calibrate_camera_motion(camera, cnc, move_mm=10.0, feed_mm_min=500.0)
        trays = center_both_markers(camera, cnc, motion, config.camera.camera_offset_mm)
        output_path = ROOT / "xy_calibration.json"
        save_xy_calibration(output_path, motion, trays)
        report = {
            "ok": True,
            "output_path": str(output_path),
            "motion": asdict(motion),
            "trays": {str(marker_id): asdict(tray) for marker_id, tray in trays.items()},
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 0
    except Exception as exc:
        REPORT_PATH.write_text(json.dumps({"ok": False, "error": str(exc)}, indent=2) + "\n")
        raise
    finally:
        camera.disconnect()
        cnc.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
