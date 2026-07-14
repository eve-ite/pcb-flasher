from __future__ import annotations

import json
from pathlib import Path

from aruco_xy import center_marker, load_motion_calibration
from config import load_config
from grbl import GrblController
from vision import CameraDevice


ROOT = Path(__file__).resolve().parent
REPORT = Path("/tmp/cnc_qr1_return_report.json")


def main() -> int:
    config = load_config(ROOT / "config.json")
    motion = load_motion_calibration(ROOT / "xy_calibration.json")
    if motion is None:
        raise RuntimeError("No saved camera-motion matrix")
    cnc = GrblController(config.cnc, lambda message: print(message, flush=True))
    camera = CameraDevice(config.camera)
    try:
        cnc.connect()
        camera.connect()
        cnc.clear_cancel()
        center_marker(camera, cnc, motion, 1, config.camera.camera_offset_mm)
        center = cnc.query_status()["MPos"]
        center_xy = (float(center[0]), float(center[1]))
        print(f"RECORDED_QR1_CENTER {center_xy}", flush=True)

        cnc.move_relative_xy(10.0, 5.0, 500.0)
        away = cnc.query_status()["MPos"]
        camera.disconnect()  # Prove return does not use vision.
        delta = (center_xy[0] - float(away[0]), center_xy[1] - float(away[1]))
        print(f"RETURN_WITH_CAMERA_CLOSED delta={delta}", flush=True)
        cnc.move_relative_xy(delta[0], delta[1], 500.0)
        final = cnc.query_status()["MPos"]
        error = ((float(final[0]) - center_xy[0]) ** 2 + (float(final[1]) - center_xy[1]) ** 2) ** 0.5
        report = {
            "ok": True,
            "qr1_center_mpos_xy_mm": center_xy,
            "test_move_away_mm": [10.0, 5.0],
            "return_command_mm": delta,
            "camera_closed_before_return": True,
            "tracked_return_error_mm": error,
        }
        REPORT.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 0
    except Exception as exc:
        REPORT.write_text(json.dumps({"ok": False, "error": str(exc)}, indent=2) + "\n")
        raise
    finally:
        camera.disconnect()
        cnc.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
