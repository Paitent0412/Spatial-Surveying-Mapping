"""Offline tests. No network, sample data, COLMAP installation or GPU required."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from reconstruction.__main__ import build_parser
from reconstruction.model import choose_model, describe_model, fused_count, read_poses
from reconstruction.photos import import_photos, prepare_output, sha256
from reconstruction.runner import Run

WORKFLOW = Path(__file__).resolve().parents[1] / "Workflow"


class TestReconstruction(unittest.TestCase):
    def setUp(self):
        WORKFLOW.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=WORKFLOW)
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.source = self.base / "原图"
        self.source.mkdir()
        self.output = self.base / "output"

    def photo(self, name, color="red", size=(16, 16)):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)
        return path

    def test_fixed_lens_preset_does_not_depend_on_sample_data(self):
        preset = WORKFLOW.parent / "reconstruction" / "fixed-lens.args"
        args = build_parser().parse_args(
            [
                f"@{preset}",
                "--images",
                str(self.source),
                "--output",
                str(self.output),
                "--dense-size",
                "1024",
            ]
        )
        self.assertTrue(args.single_camera)
        self.assertEqual((args.feature_size, args.dense_size, args.threads), (2400, 1024, 8))
        self.assertEqual(args.pattern, "*")
        self.assertFalse(args.sparse_only)

    def test_original_names_bytes_and_order(self):
        a = self.photo("1 前/图.jpg")
        b = self.photo("2 后/图.jpg", "blue")
        hashes = [sha256(a), sha256(b)]
        records = import_photos(self.source, self.output, True)
        self.assertEqual([r["source"] for r in records], ["1 前/图.jpg", "2 后/图.jpg"])
        self.assertEqual([r["image"] for r in records], ["000001.jpg", "000002.jpg"])
        self.assertEqual([r["sha256"] for r in records], hashes)
        self.assertEqual([sha256(self.output / r["image"]) for r in records], hashes)
        self.assertEqual([sha256(a), sha256(b)], hashes)
        self.assertEqual(records[0]["size"], [16, 16])

    def test_no_overwrite_or_nested_output(self):
        for path in (
            self.source,
            self.source / "run",
            self.base,
            WORKFLOW.parent / "out",
            WORKFLOW / ".." / "out",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                prepare_output(self.source, path)
        prepare_output(self.source, self.output)
        with self.assertRaises(FileExistsError):
            prepare_output(self.source, self.output)

    def test_duplicate_and_too_few_images(self):
        self.photo("a.jpg")
        with self.assertRaisesRegex(ValueError, "至少"):
            import_photos(self.source, self.output, False)
        self.photo("b.jpg")
        with self.assertRaisesRegex(ValueError, "b.jpg.*a.jpg"):
            import_photos(self.source, self.base / "again", False)

    def test_bad_photo_names_are_actionable(self):
        (self.source / "损坏.jpg").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "损坏.jpg"):
            import_photos(self.source, self.output, False)

    def test_unsupported_file_is_not_silently_skipped(self):
        (self.source / "view.heic").touch()
        with self.assertRaisesRegex(ValueError, "view.heic"):
            import_photos(self.source, self.output, False)

    def test_explicit_filter_ignores_auxiliary_files(self):
        self.photo("a.png")
        self.photo("b.PNG", "green")
        (self.source / "c_P.txt").touch()
        photos = import_photos(self.source, self.output, True, "*.png")
        self.assertEqual([p["source"] for p in photos], ["a.png", "b.PNG"])

    def test_mixed_dimensions(self):
        self.photo("a.jpg")
        self.photo("b.png", size=(32, 16))
        with self.assertRaisesRegex(ValueError, "b.png"):
            import_photos(self.source, self.output, True)
        self.assertEqual(len(import_photos(self.source, self.base / "multi", False)), 2)

    def test_pose_pairs_missing_images_and_component_choice(self):
        (self.base / "images.txt").write_text(
            "# comment\n9 1 0 0 0 4 5 6 3 a.jpg\n\n4 0 1 0 0 7 8 9 3 b.jpg\n1 2 -1 3 4 83\n",
            encoding="utf-8",
        )
        (self.base / "points3D.txt").write_text(
            "# points\n83 1 2 3 255 254 253 0.25 4 1 9 0\n", encoding="utf-8"
        )
        component = describe_model(self.base, {"a.jpg": "1", "b.jpg": "2", "c.jpg": "3"})
        self.assertEqual(component["missing"], ["3"])
        self.assertEqual(component["mean_error_px"], 0.25)
        self.assertEqual(component["poses"]["a.jpg"]["observations"], 0)
        self.assertEqual(component["poses"]["b.jpg"]["observations"], 1)
        self.assertEqual(component["poses"]["b.jpg"]["q_wxyz"], [0, 1, 0, 0])
        self.assertEqual(component["poses"]["b.jpg"]["t"], [7, 8, 9])
        larger = dict(component, registered=3)
        self.assertIs(choose_model([dict(component, points=100), larger]), larger)
        with self.assertRaises(ValueError):
            choose_model([dict(component, points=0)])
        with self.assertRaises(ValueError):
            describe_model(self.base, {"a.jpg": "1"})

    def test_reject_invalid_poses(self):
        path = self.base / "images.txt"
        for row in (
            "1 1 0 0 0 1 2 3 1 a.jpg\n",
            "1 0 0 0 0 1 2 3 1 a.jpg\n\n",
            "1 1 0 0 0 nan 2 3 1 a.jpg\n\n",
            "1 1 0 0 0 1 2 3 1 a.jpg\n1 2\n",
            "1 1 0 0 0 1 2 3 1 a.jpg\n\n1 1 0 0 0 1 2 3 1 b.jpg\n\n",
        ):
            path.write_text(row, encoding="utf-8")
            with self.subTest(row=row), self.assertRaises(ValueError):
                read_poses(path)

    def test_reject_corrupt_sparse_point(self):
        (self.base / "images.txt").write_text("1 1 0 0 0 1 2 3 1 a.jpg\n\n", encoding="utf-8")
        for row in ["83 1 2", "83 nan 2 3 0 0 0 1.1 4 1 9 0", "83 1 2 3 0 0 0 inf 4 1 9 0"]:
            (self.base / "points3D.txt").write_text(row, encoding="utf-8")
            with self.subTest(row=row), self.assertRaises(ValueError):
                describe_model(self.base, {"a.jpg": "1"})

    def test_invalid_input_records_filename_before_calling_colmap(self):
        (self.source / "bad.jpg").touch()
        run = Run(Path(sys.executable), self.output, {"single_camera": False, "pattern": "*"})
        with self.assertRaisesRegex(ValueError, "bad.jpg"):
            run.execute(self.source)
        report = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(report["steps"], [])
        self.assertIn("bad.jpg", report["error"])

    def test_cloud_payload_must_exist_and_match(self):
        path = self.base / "fused.ply"
        header = (
            b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
            b"property float x\nproperty float y\nproperty float z\n"
            b"property uchar red\nend_header\n"
        )
        path.write_bytes(header + bytes(26))
        self.assertEqual(fused_count(path), 2)
        for data in (
            header,
            header + bytes(25),
            header + bytes(27),
            header.replace(b"vertex 2", b"vertex 0"),
            b"garbage",
            header[:-12],
        ):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                fused_count(path)

    def test_failed_command_preserves_report_and_inputs(self):
        self.photo("a.jpg")
        self.photo("b.jpg", "blue")
        run = Run(Path(sys.executable), self.output, {"single_camera": True, "pattern": "*"})
        with patch.object(run, "command", side_effect=RuntimeError("test failure")):
            with self.assertRaises(RuntimeError):
                run.execute(self.source)
        report = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["scale"], "unscaled")
        self.assertIn("test failure", report["error"])
        self.assertEqual(report["photo_count"], 2)
        self.assertNotIn("cloud", report)

    def test_cloud_checks_every_xyz_even_if_other_properties_are_interleaved(self):
        path = self.base / "nonfinite.ply"
        count = 90_001
        header = (
            f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n"
            "property float x\nproperty uchar red\nproperty float y\nproperty float z\n"
            "end_header\n"
        ).encode("ascii")
        valid = struct.pack("<fBff", 1, 255, -2, 3)
        prefix = header + valid * (count - 1)
        path.write_bytes(prefix + valid)
        self.assertEqual(fused_count(path), count)
        for bad in ((float("nan"), 0, 1), (2, float("inf"), 3), (1, 2, -float("inf"))):
            path.write_bytes(prefix + struct.pack("<fBff", bad[0], 255, bad[1], bad[2]))
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, str(count)):
                fused_count(path)

    def test_stereo_progress_counts_only_selected_nonempty_files(self):
        folder = self.output / "dense" / "stereo" / "depth_maps"
        folder.mkdir(parents=True)
        for name in (
            "a.png.photometric",
            "b.png.photometric",
            "a.png.geometric",
            "other.geometric",
        ):
            (folder / f"{name}.bin").write_bytes(b"data")
        (folder / "b.png.geometric.bin").touch()
        run = Run(Path(sys.executable), self.output, {})
        run.report.update(
            selected_model="1",
            models=[{"model": "1", "registered": 2, "poses": {"a.png": {}, "b.png": {}}}],
        )
        with patch("builtins.print") as log:
            run.stereo_progress()
            run.stereo_progress()
            log.assert_called_once()
        self.assertEqual(run.report["depth_maps"], {"photometric": 2, "geometric": 1})


if __name__ == "__main__":
    unittest.main()
