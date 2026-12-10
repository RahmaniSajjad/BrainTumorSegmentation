import unittest
from pathlib import Path
class TestLoraTerminalContract(unittest.TestCase):
    def test_terminal_fields_and_guard_are_present(self):
        source=(Path(__file__).resolve().parents[1]/'src/sam21/lora.py').read_text()
        for name in ('"completed"','"early_stopped"','"last_epoch"','"best_epoch"','"stop_reason"'):
            self.assertIn(name,source)
        self.assertIn('checkpoint is terminal',source)
if __name__=='__main__':unittest.main()
