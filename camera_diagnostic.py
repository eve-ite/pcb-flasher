from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2


FRAME_PATH = Path("/tmp/cnc_usb_camera.jpg")
REPORT_PATH = Path("/tmp/cnc_camera_diagnostic.json")


def main() -> int:
    camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    report: dict[str, object] = {"camera_index": camera_index, "opened": False}
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    try:
        if not capture.isOpened():
            report["error"] = "Could not open the attached USB camera"
            return 1
        report["opened"] = True
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        frame = None
        for _ in range(20):
            ok, candidate = capture.read()
            if ok:
                frame = candidate
        if frame is None:
            report["error"] = "Camera opened but did not return a frame"
            return 1

        cv2.imwrite(str(FRAME_PATH), frame)
        report["frame_path"] = str(FRAME_PATH)
        report["frame_width"] = int(frame.shape[1])
        report["frame_height"] = int(frame.shape[0])

        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(frame)
        markers = []
        if ids is not None:
            for marker_id, marker_corners in zip(ids.flatten(), corners):
                points = marker_corners.reshape(4, 2)
                center = points.mean(axis=0)
                markers.append(
                    {
                        "id": int(marker_id),
                        "center_px": [float(center[0]), float(center[1])],
                        "corners_px": [[float(x), float(y)] for x, y in points],
                    }
                )
        report["markers"] = markers
        return 0
    finally:
        capture.release()
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
