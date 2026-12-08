import unittest

import numpy as np

from app.predictor import (
    compute_motion_metrics,
    evaluate_prediction_quality,
    trim_active_sign_window,
)


class PredictorLogicTests(unittest.TestCase):
    def test_idle_frames_fail_motion_and_quality_gates(self) -> None:
        idle = np.full((32, 64, 64, 3), 120, dtype=np.float32)
        motion_score, peak_motion = compute_motion_metrics(idle)
        self.assertEqual(motion_score, 0.0)
        self.assertEqual(peak_motion, 0.0)

        ok, detail = evaluate_prediction_quality(
            [{"label": 85, "class_name": "পুলিশ", "confidence": 0.47}],
            motion_score=motion_score,
            peak_motion=peak_motion,
        )
        self.assertFalse(ok)
        self.assertIsNotNone(detail)

    def test_accepts_60_to_70_percent_matched_gestures_with_clear_margin(self) -> None:
        # 42% confidence with 30% margin over #2 should be accepted.
        ok, detail = evaluate_prediction_quality(
            [
                {"label": 1, "class_name": "পানি", "confidence": 0.42},
                {"label": 2, "class_name": "মা", "confidence": 0.12},
            ],
            motion_score=4.5,
            peak_motion=8.0,
        )
        self.assertTrue(ok)
        self.assertIsNone(detail)

    def test_rejects_ambiguous_low_confidence_predictions(self) -> None:
        ok, detail = evaluate_prediction_quality(
            [
                {"label": 1, "class_name": "সাদা", "confidence": 0.28},
                {"label": 2, "class_name": "আমার", "confidence": 0.24},
            ],
            motion_score=4.5,
            peak_motion=8.0,
        )
        self.assertFalse(ok)
        self.assertIsNotNone(detail)

    def test_trims_leading_and_trailing_idle_frames(self) -> None:
        frames = [np.zeros((32, 32, 3), dtype=np.float32) for _ in range(10)]
        for i in range(14):
            frames.append(np.full((32, 32, 3), i * 15.0, dtype=np.float32))
        frames.extend([np.full((32, 32, 3), 195.0, dtype=np.float32) for _ in range(8)])

        trimmed = trim_active_sign_window(frames, 32)
        self.assertEqual(trimmed.shape, (32, 32, 32, 3))
        mean_motion, _ = compute_motion_metrics(trimmed)
        self.assertGreater(mean_motion, 5.0)


if __name__ == "__main__":
    unittest.main()
