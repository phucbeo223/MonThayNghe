"""The unified entry point forwards options to the requested command only."""

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skin_vit.__main__ import main


class CommandTests(unittest.TestCase):
    def test_global_help_does_not_load_a_model_or_run_a_command(self):
        with patch("skin_vit.__main__.importlib.import_module") as load:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                main(["--help"])
            self.assertEqual(stopped.exception.code, 0)
            load.assert_not_called()

    def test_training_options_are_forwarded_and_argv_is_restored(self):
        previous = sys.argv
        received = []
        command = Mock(side_effect=lambda: received.extend(sys.argv[1:]))
        with patch("skin_vit.__main__.importlib.import_module", return_value=SimpleNamespace(main=command)) as load:
            main(["train", "--smoke", "--device", "cpu"])
        load.assert_called_once_with(".training.cli", package="skin_vit")
        self.assertEqual(received, ["--smoke", "--device", "cpu"])
        self.assertIs(sys.argv, previous)

    def test_command_help_is_forwarded_instead_of_starting_work(self):
        received = []
        with patch("skin_vit.__main__.importlib.import_module", return_value=SimpleNamespace(main=lambda: received.extend(sys.argv[1:]))):
            main(["cache", "--help"])
        self.assertEqual(received, ["--help"])


if __name__ == "__main__":
    unittest.main()
