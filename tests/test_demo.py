import tempfile
import unittest
from pathlib import Path
import pandas as pd
from research_platform.demo import run_demo, load_report
from research_platform.data import make_synthetic_panel
from research_platform.cross_section import build_features


class ResearchTests(unittest.TestCase):
    def test_future_prices_do_not_change_past_signals(self):
        panel = make_synthetic_panel()
        before = build_features(panel)
        panel.close.iloc[-20:] *= 1.001
        for name, frame in build_features(panel).items():
            pd.testing.assert_frame_equal(frame.iloc[:-20], before[name].iloc[:-20])

    def test_replay_resume_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(run_demo(root, stop_after="research")["status"], "checkpoint")
            result = run_demo(root, resume=True)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["evaluation"]), 5)
            self.assertEqual(set(result["portfolios"]), {"long_only", "long_short"})
            execution = result["execution"]
            self.assertEqual(execution["fills"], 383)
            self.assertAlmostEqual(execution["backtest_nav_difference"], 0, places=7)
            self.assertEqual(execution["reconciliation"]["pending"], [])
            self.assertEqual(result, run_demo(root, resume=True))
            (root / "input.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                load_report(root)
