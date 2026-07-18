import json
import tempfile
import unittest
from pathlib import Path

from factory_programmer import (
    FactoryRunJournal,
    ProgramClassification,
    parse_program_result,
)


IMAGE_HASH = "7c360bc7895aaa2b3b86cb4a5ea00a689ddeb46a1d0f12f2558769fd2a43ae11"


class FactoryProgrammerTests(unittest.TestCase):
    def test_pass_requires_matching_hash_and_exact_final_line(self) -> None:
        result = parse_program_result(
            0,
            "work output\nPROVISION PASS image_sha256=7c360bc7 otp=burned\n",
            IMAGE_HASH,
            12.5,
        )
        self.assertEqual(result.classification, ProgramClassification.PASS)
        self.assertEqual(result.otp_state, "burned")

    def test_zero_exit_without_result_is_infrastructure_failure(self) -> None:
        result = parse_program_result(0, "looks okay\n", IMAGE_HASH, 1.0)
        self.assertEqual(result.classification, ProgramClassification.INFRASTRUCTURE_FAILURE)

    def test_provision_line_must_be_the_final_nonempty_line(self) -> None:
        result = parse_program_result(
            0,
            "PROVISION PASS image_sha256=7c360bc7 otp=skipped\nunexpected tail\n",
            IMAGE_HASH,
            1.0,
        )
        self.assertEqual(result.classification, ProgramClassification.INFRASTRUCTURE_FAILURE)

    def test_wrong_image_hash_is_never_accepted(self) -> None:
        result = parse_program_result(
            0,
            "PROVISION PASS image_sha256=deadbeef otp=skipped\n",
            IMAGE_HASH,
            1.0,
        )
        self.assertEqual(result.classification, ProgramClassification.INFRASTRUCTURE_FAILURE)

    def test_repo_reported_failure_is_target_failure(self) -> None:
        result = parse_program_result(
            1,
            "PROVISION FAIL step=verify reason=mismatch-at-0x3000\n",
            IMAGE_HASH,
            7.0,
        )
        self.assertEqual(result.classification, ProgramClassification.TARGET_FAILURE)
        self.assertEqual(result.step, "verify")

    def test_tool_exit_is_infrastructure_failure(self) -> None:
        result = parse_program_result(
            2,
            "PROVISION FAIL step=preflight reason=artifact-integrity-failed\n",
            IMAGE_HASH,
            0.1,
        )
        self.assertEqual(result.classification, ProgramClassification.INFRASTRUCTURE_FAILURE)

    def test_cancelled_attempt_is_interrupted_even_if_output_is_partial(self) -> None:
        result = parse_program_result(
            None,
            "OTP blank; burning\n",
            IMAGE_HASH,
            2.0,
            cancelled=True,
        )
        self.assertEqual(result.classification, ProgramClassification.INTERRUPTED)

    def test_journal_replaces_file_atomically_and_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            journal = FactoryRunJournal(path)
            journal.save({"status": "running", "results": {"1": {"status": "pass"}}})
            loaded = journal.load()
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["status"], "running")
            self.assertEqual(loaded["results"]["1"]["status"], "pass")
            self.assertEqual(loaded["schema_version"], 1)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
