import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_qwen_group_controls", ROOT / "scripts" / "run_qwen_group_controls.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class QwenGroupControlsTests(unittest.TestCase):
    def test_max_projected_area_uses_visible_camera_with_largest_box(self):
        candidate = {"projected_boxes": [None, [1, 2, 11, 12], [0, 0, 4, 4]]}
        self.assertEqual(MODULE.max_projected_area(candidate), 100.0)

    def test_missing_projection_has_zero_area(self):
        self.assertEqual(MODULE.max_projected_area({"projected_boxes": [None] * 7}), 0.0)

    def test_flattening_preserves_unknown_label_and_group_identity(self):
        group = {
            "log_id": "log-a",
            "prompt": "find the target",
            "timestamp_ns": 123,
            "candidates": [
                {"track_id": "t0", "label": 0, "projected_boxes": [None] * 7, "name": "CAR"},
                {"track_id": "t1", "label": None, "projected_boxes": [None] * 7, "name": "CAR"},
            ],
        }
        rows = MODULE.as_control_rows([group], [group])
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[1]["label"])
        self.assertEqual(rows[0]["log_id"], "log-a")
        self.assertEqual(rows[0]["timestamp_ns"], 123)


if __name__ == "__main__":
    unittest.main()
