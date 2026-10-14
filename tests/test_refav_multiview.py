import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from driveone.data import refav_multiview_export as export
from driveone.data.refav_candidate_sources import pool_hash
from build_refav_prompt_split import normalize_prompt
from train_refav_baselines import ranking_metrics


class RefAVMultiviewTests(unittest.TestCase):
    def _source_row(self, temp: Path, track_id: str, timestamp: int = 10):
        projections = []
        for index, camera in enumerate(export.RING_CAMERAS):
            image = temp / f"{camera}.jpg"
            image.write_bytes(b"test")
            projections.append({
                "camera_name": camera,
                "image_path": str(image),
                "image_timestamp_ns": timestamp + index,
                "timestamp_delta_ns": index,
                "box": [10 + index, 20, 40 + index, 80] if index == 2 else None,
            })
        return {
            "log_id": "log", "timestamp_ns": timestamp, "track_id": track_id,
            "name": "REGULAR_VEHICLE", "translation_m": [1.0, 2.0, 3.0],
            "size": [4.0, 2.0, 1.5], "rotation": [], "score": 0.8,
            "distance_m": 2.2, "synthetic_ego": False,
            "camera_projections": json.dumps(projections),
        }

    def test_fixed_camera_order_and_unknown_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            rows = [self._source_row(temp, "1"), self._source_row(temp, "2")]
            group = {
                "source": "le3de2e_causal", "log_id": "log", "timestamp_ns": 10,
                "prompt": "a vehicle", "split": "train", "candidate_count": 2,
                "labels": [None, 0], "pool_hash": pool_hash(rows),
            }
            old_pose = export._pose_table
            old_transform = export._ego_translation
            try:
                export._pose_table = lambda _: type("Pose", (), {"index": [10], "loc": {10: {}}})()
                export._ego_translation = lambda city, pose: [1.0, 2.0, 3.0]
                tracker = {
                    ("log", 10, track): {"raw_tracker_label": 0, "tracker_name": "REGULAR_VEHICLE", "tracker_score": 0.8}
                    for track in ("1", "2")
                }
                output, details = export.build_multiview_groups(
                    groups=[group], source_rows={"log": rows}, sensor_root=temp,
                    tracker_index=tracker, shuffle_seed=0,
                )
            finally:
                export._pose_table = old_pose
                export._ego_translation = old_transform
            value = output[0]
            self.assertEqual(value["camera_names"], list(export.RING_CAMERAS))
            self.assertEqual(len(value["camera_frames"]), 7)
            self.assertEqual(len(value["candidates"]), 2)
            self.assertIn(None, [candidate["label"] for candidate in value["candidates"]])
            self.assertFalse(details["candidate_membership_changed"])

    def test_camera_frame_policy_rejects_missing_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            row = self._source_row(temp, "1")
            value = json.loads(row["camera_projections"])
            row["camera_projections"] = json.dumps(value[:-1])
            with self.assertRaises(export.BaselineExportError):
                export._camera_entries(row)

    def test_prompt_normalization_collapses_case_and_whitespace(self):
        self.assertEqual(normalize_prompt("  A   Vehicle\nAhead "), "a vehicle ahead")

    def test_operational_metrics_keep_unknowns_and_labeled_only_is_separate(self):
        rows = [{"label": 0}, {"label": 1}, {"label": None}]
        metrics = ranking_metrics({("log", "prompt", 1): rows}, {id(rows[0]): 0.9, id(rows[1]): 0.1, id(rows[2]): 0.8})
        self.assertEqual(metrics["unknown_count"], 1)
        self.assertEqual(metrics["positive_count"], 1)
        self.assertAlmostEqual(metrics["mAP"], 1.0)
        self.assertAlmostEqual(metrics["labeled_only_mAP"], 1.0)


if __name__ == "__main__":
    unittest.main()
