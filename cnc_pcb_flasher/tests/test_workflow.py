import unittest
import sys
import threading
from dataclasses import replace
from pathlib import Path

from config import BoardConfig, FlashConfig, load_config
from geometry import RigidTransform
from grbl import GrblController
from workflow import MoveKind, execute_flash_moves, generate_flash_moves


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(PROJECT_ROOT / "config.json")
        original = self.config.sheet("A")
        boards = tuple(
            BoardConfig(
                board_id=f"A{index + 1:02d}",
                nominal_fiducial_mm=(float(index % 5 * 10), float(index // 5 * 12)),
            )
            for index in range(20)
        )
        self.sheet = replace(original, fiducial_to_pin_mm=(2.0, 3.0), boards=boards)

    def test_generates_six_safe_actions_per_board(self) -> None:
        transform = RigidTransform(theta_rad=0.0, tx_mm=1.0, ty_mm=-1.0)

        moves = generate_flash_moves(self.sheet, transform, self.config)

        self.assertEqual(len(moves), 120)
        first = moves[:6]
        self.assertEqual(
            [move.kind for move in first],
            [
                MoveKind.MOVE_Z,
                MoveKind.MOVE_XY,
                MoveKind.MOVE_Z,
                MoveKind.DWELL,
                MoveKind.FLASH,
                MoveKind.MOVE_Z,
            ],
        )
        self.assertEqual(first[0].z_mm, self.config.motion.safe_z_mm)
        self.assertEqual((first[1].x_mm, first[1].y_mm), (3.0, 2.0))
        self.assertEqual(first[2].z_mm, self.config.motion.contact_z_mm)
        self.assertEqual(first[-1].z_mm, self.config.motion.safe_z_mm)

    def test_dry_run_requires_neither_cnc_connection_nor_flash_hook(self) -> None:
        moves = generate_flash_moves(
            self.sheet,
            RigidTransform(theta_rad=0.0, tx_mm=0.0, ty_mm=0.0),
            self.config,
        )
        messages: list[str] = []
        cnc = GrblController(self.config.cnc)

        execute_flash_moves(moves, cnc, self.config, dry_run=True, log=messages.append)

        self.assertEqual(len(messages), 120)
        self.assertTrue(all(message.startswith("DRY RUN") for message in messages))

    def test_programmer_failure_retracts_from_contact_z(self) -> None:
        moves = generate_flash_moves(
            self.sheet,
            RigidTransform(theta_rad=0.0, tx_mm=0.0, ty_mm=0.0),
            self.config,
        )[:6]
        config = replace(
            self.config,
            flash=FlashConfig(
                mode="command",
                command=(sys.executable, "-c", "import sys; sys.exit(2)"),
                timeout_s=5.0,
            ),
        )

        class FakeCnc:
            connected = True

            def __init__(self) -> None:
                self.cancel_event = threading.Event()
                self.z_moves: list[float] = []

            def clear_cancel(self) -> None:
                self.cancel_event.clear()

            def move_z(self, z: float, feed: float) -> None:
                self.z_moves.append(z)

            def move_xy(self, x: float, y: float, feed: float) -> None:
                pass

            def dwell(self, seconds: float) -> None:
                pass

        cnc = FakeCnc()
        with self.assertRaisesRegex(RuntimeError, "Flash failed"):
            execute_flash_moves(moves, cnc, config, dry_run=False, log=lambda message: None)

        self.assertEqual(
            cnc.z_moves,
            [config.motion.safe_z_mm, config.motion.contact_z_mm, config.motion.safe_z_mm],
        )


if __name__ == "__main__":
    unittest.main()
