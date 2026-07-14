from __future__ import annotations

import sys

import cv2
import numpy as np


def main() -> int:
    camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera index {camera_index}")

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    window = "CNC USB Camera - Q or Esc to close"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                continue
            corners, ids, rejected = detector.detectMarkers(frame)
            annotated = frame.copy()
            height, width = annotated.shape[:2]
            cv2.drawMarker(
                annotated,
                (width // 2, height // 2),
                (255, 180, 0),
                cv2.MARKER_CROSS,
                28,
                2,
            )
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
                detected = ", ".join(str(int(marker_id)) for marker_id in ids.flatten())
                status = f"Detected IDs: {detected}"
                color = (0, 200, 0)
                for marker_id, marker_corners in zip(ids.flatten(), corners):
                    points = marker_corners.reshape(4, 2)
                    for index, point in enumerate(points):
                        position = tuple(np.rint(point).astype(int))
                        cv2.putText(
                            annotated,
                            f"{int(marker_id)}:{index}",
                            position,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
            else:
                status = "No ArUco markers detected"
                color = (0, 0, 255)
            cv2.putText(annotated, status, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            cv2.putText(
                annotated,
                f"Rejected candidates: {len(rejected)}",
                (20, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
