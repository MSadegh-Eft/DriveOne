import tempfile
import unittest
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from driveone.data.refav_expansion import (  # noqa: E402
    RING_CAMERAS,
    build_log_plan,
    inventory_log,
)


class RefAVExpansionTests(unittest.TestCase):
    def _complete_log(self, root: Path, log_id: str) -> None:
        log = root / log_id
        (log / "calibration").mkdir(parents=True)
        (log / "map").mkdir(parents=True)
        (log / "sensors" / "cameras").mkdir(parents=True)
        for relative in (
            "city_SE3_egovehicle.feather",
            "calibration/intrinsics.feather",
            "calibration/egovehicle_SE3_sensor.feather",
        ):
            path = log / relative
            path.write_bytes(b"metadata")
        (log / "map" / "map.json").write_bytes(b"map")
        for camera in RING_CAMERAS:
            directory = log / "sensors" / "cameras" / camera
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "1.jpg").write_bytes(b"image")

    def test_inventory_requires_all_ring_cameras_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._complete_log(root, "log-a")
            result = inventory_log(root / "log-a", "log-a")
            self.assertTrue(result["all_seven_cameras"])
            self.assertTrue(result["metadata_complete"])
            self.assertTrue(result["complete_for_refav_projection"])
            (root / "log-a" / "sensors" / "cameras" / RING_CAMERAS[0] / "1.jpg").unlink()
            result = inventory_log(root / "log-a", "log-a")
            self.assertFalse(result["complete_for_refav_projection"])

    def test_plan_preserves_old_assignments_and_uses_local_logs_first(self):
        complete = {f"log-{index:02d}": {"complete_for_refav_projection": True} for index in range(14)}
        plan = {"splits": {"train": ["log-00"], "validation": ["log-01"], "test": ["log-02"]}}
        logs = [f"log-{index:02d}" for index in range(50)]
        result = build_log_plan(
            annotation_logs=logs,
            tracker_logs=logs,
            local_inventory=complete,
            preserved_plan=plan,
            seed=7,
        )
        self.assertEqual({split: len(values) for split, values in result["splits"].items()}, {"train": 24, "validation": 8, "test": 8})
        self.assertEqual(result["splits"]["train"][0], "log-00")
        self.assertEqual(result["splits"]["validation"][0], "log-01")
        self.assertEqual(result["splits"]["test"][0], "log-02")
        all_selected = [log for values in result["splits"].values() for log in values]
        self.assertEqual(len(all_selected), len(set(all_selected)))
        self.assertTrue(set(result["local_complete_logs_used"]).issubset(set(complete)))


if __name__ == "__main__":
    unittest.main()
