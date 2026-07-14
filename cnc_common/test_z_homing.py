import unittest

from cnc_common.z_homing import ZHomingConfig, home_z


class RecordingDriver:
    def __init__(self) -> None:
        self.active = False
        self.calls: list[tuple] = []

    def z_limit_active(self) -> bool:
        return self.active

    def approach_z_limit(self, distance_mm, feed_mm_min, label) -> None:
        self.calls.append(("approach", distance_mm, feed_mm_min, label))
        self.active = True

    def move_relative_z(self, distance_mm, feed_mm_min, label) -> None:
        self.calls.append(("move", distance_mm, feed_mm_min, label))
        self.active = False

    def set_work_z_zero(self) -> None:
        self.calls.append(("zero",))

    def log_homing(self, message: str) -> None:
        pass


class ZHomingTests(unittest.TestCase):
    def test_three_contacts_zero_then_final_pull_off(self) -> None:
        driver = RecordingDriver()
        home_z(driver, ZHomingConfig())
        approaches = [call for call in driver.calls if call[0] == "approach"]
        self.assertEqual([call[3] for call in approaches], ["fast seek", "slow locate 1/2", "slow locate 2/2"])
        self.assertEqual(driver.calls[-2], ("zero",))
        self.assertEqual(driver.calls[-1][0], "move")


if __name__ == "__main__":
    unittest.main()
