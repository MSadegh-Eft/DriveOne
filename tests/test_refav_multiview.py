import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from driveone.data import refav_multiview_export as export
from driveone.data.refav_candidate_sources import pool_hash
from build_refav_prompt_split import normalize_prompt, build_prompt_split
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
        metrics = ranking_metrics({("log", "prompt", 1): rows}, {id(rows[0]): 0.9, id(rows[1]): 0.1, id(rows[2]): 1.0})
        self.assertEqual(metrics["unknown_count"], 1)
        self.assertEqual(metrics["positive_count"], 1)
        self.assertAlmostEqual(metrics["mAP"], 0.5)
        self.assertAlmostEqual(metrics["labeled_only_mAP"], 1.0)

    def test_split_solver_balances_shared_prompts_without_moving_logs(self):
        rows = []
        for split in ("train", "validation", "test"):
            for prompt in ("A", "B", "C"):
                rows.append({"log_id": split, "standard_split": split, "prompt": prompt, "candidates": [{"label": 0}, {"label": 1}]})
        result = build_prompt_split(rows, min_rankable=1, min_prompts=1)
        self.assertTrue(result["valid"])
        self.assertFalse(any(result["prompt_overlap"].values()))
        self.assertEqual(set(result["prompt_owners"].values()), {"train", "validation", "test"})
        rows.append(dict(rows[0], standard_split="test"))
        with self.assertRaises(ValueError):
            build_prompt_split(rows, min_rankable=1, min_prompts=1)

    def test_all_modes_finite_backward_with_no_projected_camera(self):
        import torch
        from train_refav_multiview_baseline import CameraScorer
        args = (torch.randn(7, 8), torch.randn(7, 3), torch.zeros(7, dtype=torch.long),
                torch.zeros(7, 7, 6), torch.randn(7, 1024), torch.randn(1024), torch.zeros(7, dtype=torch.long))
        counts = {}
        for mode in ("candidate_only", "metadata_only", "front_task_id", "all_task_id", "front_pooled", "all_pooled"):
            model = CameraScorer(mode, 2, 3)
            values = model(*args)
            self.assertEqual(tuple(values.shape), (7,))
            self.assertTrue(torch.isfinite(values).all())
            values.sum().backward()
            for parameter in model.parameters():
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all(), mode)
            counts[mode] = sum(p.numel() for p in model.parameters())
        self.assertEqual(counts["front_pooled"], counts["all_pooled"])
        self.assertEqual(counts["front_task_id"], counts["all_task_id"])

    def test_box_normalization_uses_each_camera_dimensions(self):
        from train_refav_multiview_baseline import box_features
        self.assertEqual(box_features([0, 0, 2048, 1550], 2048, 1550), [0, 0, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
