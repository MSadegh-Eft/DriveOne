import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from PIL import Image, ImageChops

from driveone.qwen_scorer import (
    build_verbalizer,
    candidate_images,
    enable_lora_input_gradients,
    known_label,
    overlay_candidate,
)


class FakeTokenizer:
    """Small tokenizer double for testing verbalizer selection."""

    def __call__(self, text, add_special_tokens=False):
        values = {" YES": [10], " NO": [11]}
        return {"input_ids": values.get(text, [20, 21])}


class QwenScorerTests(unittest.TestCase):
    def _group(self, directory: Path):
        cameras = [
            "ring_front_center", "ring_front_left", "ring_front_right",
            "ring_rear_left", "ring_rear_right", "ring_side_left", "ring_side_right",
        ]
        frames = []
        for camera in cameras:
            path = directory / f"{camera}.png"
            Image.new("RGB", (100, 80), (10, 20, 30)).save(path)
            frames.append({"camera_name": camera, "image_path": str(path)})
        return {
            "camera_frames": frames,
            "candidates": [],
        }

    def test_contact_sheet_keeps_all_seven_views_and_fixed_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            group = self._group(Path(directory))
            candidate = {"projected_boxes": [[10, 10, 40, 40]] * 7}
            images = candidate_images(group, candidate)
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0].size, (896, 336))

    def test_overlay_does_not_modify_source_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            original = Image.new("RGB", (50, 40), (1, 2, 3))
            original.save(path)
            before = Image.open(path).copy()
            marked = overlay_candidate(path, [5, 5, 20, 20])
            after = Image.open(path)
            self.assertIsNone(ImageChops.difference(before, after).getbbox())
            self.assertIsNotNone(ImageChops.difference(marked, before).getbbox())

    def test_missing_camera_frame_uses_explicit_placeholder(self):
        image = overlay_candidate(None, None)
        self.assertEqual(image.size, (224, 168))
        self.assertEqual(image.mode, "RGB")

    def test_verbalizer_requires_single_token_yes_and_no(self):
        verbalizer = build_verbalizer(FakeTokenizer())
        self.assertEqual(verbalizer.relevant_id, 10)
        self.assertEqual(verbalizer.not_relevant_id, 11)
        self.assertEqual(verbalizer.relevant_text, " YES")
        self.assertEqual(verbalizer.not_relevant_text, " NO")

    def test_unknown_label_is_preserved(self):
        self.assertIsNone(known_label({"label": None}))
        self.assertIsNone(known_label({"label": 99}))
        self.assertEqual(known_label({"label": 0}), 1)
        self.assertEqual(known_label({"label": 1}), 0)
        self.assertEqual(known_label({"label": 2}), 0)

    def test_input_gradient_helper_uses_base_model_hook(self):
        class Base:
            def __init__(self):
                self.called = False

            def enable_input_require_grads(self):
                self.called = True

        class Wrapper:
            def __init__(self):
                self.base = Base()

            def get_base_model(self):
                return self.base

        wrapper = Wrapper()
        enable_lora_input_gradients(wrapper)
        self.assertTrue(wrapper.base.called)

    def test_smoke_group_selection_round_robins_logs(self):
        from scripts.train_qwen_refav_scorer import select_groups

        rows = []
        for log_id in ("log-b", "log-a", "log-c"):
            for timestamp in (1, 2):
                rows.append({"log_id": log_id, "prompt": "q", "timestamp_ns": timestamp, "standard_split": "train"})
        selected = select_groups(rows, "train", 3)
        self.assertEqual([row["log_id"] for row in selected], ["log-a", "log-b", "log-c"])

    def test_group_selection_can_apply_exact_prompt_manifest(self):
        from scripts.train_qwen_refav_scorer import select_groups

        rows = [
            {"log_id": "a", "prompt": "Vehicle  ahead", "timestamp_ns": 1, "standard_split": "train"},
            {"log_id": "b", "prompt": "other", "timestamp_ns": 2, "standard_split": "train"},
        ]
        manifest = {"valid": True, "prompt_owners": {"vehicle ahead": "train", "other": "test"}}
        selected = select_groups(rows, "train", None, manifest)
        self.assertEqual(len(selected), 1)

    def test_candidate_cap_keeps_positive_and_negative(self):
        from scripts.train_qwen_refav_scorer import limit_group_candidates

        group = {"candidates": [{"label": 1}, {"label": None}, {"label": 0}, {"label": 2}]}
        capped = limit_group_candidates(group, 2)
        self.assertEqual({candidate["label"] for candidate in capped["candidates"]}, {0, 1})


if __name__ == "__main__":
    unittest.main()
