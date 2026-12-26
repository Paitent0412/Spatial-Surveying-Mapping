"""Run the COLMAP command-line program without a shell or shared database."""

import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import PIL
import psutil

from .model import choose_model, describe_model, fused_count
from .photos import import_photos, prepare_output, sha256


def write_json(path: Path, data: dict | list) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Run:
    def __init__(self, executable: Path, output: Path, options: dict):
        self.executable = executable
        self.output = output
        self.options = options
        self.start = time.monotonic()
        self.report = {
            "schema": 1,
            "started_utc": utc_now(),
            "status": "running",
            "scale": "unscaled",
            "pose_convention": "world_to_camera_x_right_y_down_z_forward",
            "options": options,
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "psutil": psutil.__version__,
            "steps": [],
        }

    def save(self) -> None:
        self.report["elapsed_s"] = round(time.monotonic() - self.start, 3)
        write_json(self.output / "run.json", self.report)

    def stereo_progress(self) -> None:
        """Count actual depth maps, independently of the format of console logs."""
        folder = self.output / "dense" / "stereo" / "depth_maps"
        selected = self.report["selected_model"]
        model = next(m for m in self.report["models"] if m["model"] == selected)
        files = {p.name for p in folder.glob("*.bin") if p.stat().st_size}
        counts = {
            kind: sum(f"{name}.{kind}.bin" in files for name in model["poses"])
            for kind in ("photometric", "geometric")
        }
        if self.report.get("depth_maps") == counts:
            return
        self.report["depth_maps"] = counts
        self.save()
        total = model["registered"]
        print(
            f"深度图文件数　光度匹配 {counts['photometric']}/{total}，"
            f"几何一致性 {counts['geometric']}/{total}",
            flush=True,
        )

    def command(self, name: str, *args: str) -> Path:
        """Run one native executable. Keep its logs even when the command fails."""
        log = self.output / "logs" / f"{name}.log"
        step = {
            "args": args,
            "log": f"logs/{log.name}",
            "started_utc": utc_now(),
            "peak_rss_bytes": 0,
            "exit_code": None,
        }
        self.report["steps"].append(step)
        self.save()
        print(f"[{name}] {args[0]}", flush=True)
        env = os.environ.copy()
        plugins = self.executable.parent.parent / "plugins"
        if os.name == "nt" and plugins.is_dir():
            env["PATH"] = str(self.executable.parent) + os.pathsep + env.get("PATH", "")
            env["QT_PLUGIN_PATH"] = str(plugins)
        started = time.monotonic()
        next_update = started + 20
        with log.open("wb") as stream:
            process = subprocess.Popen(
                [str(self.executable), *args],
                cwd=self.output,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                child = psutil.Process(process.pid)
                while process.poll() is None:
                    memory = child.memory_info()
                    peak = getattr(memory, "peak_rss", getattr(memory, "peak_wset", memory.rss))
                    step["peak_rss_bytes"] = max(step["peak_rss_bytes"], peak)
                    if name == "stereo" and time.monotonic() >= next_update:
                        self.stereo_progress()
                        next_update = time.monotonic() + 20
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        pass
            except psutil.NoSuchProcess:
                process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                step["exit_code"] = process.wait()
                step["elapsed_s"] = round(time.monotonic() - started, 3)
                self.save()
        if process.returncode:
            raise RuntimeError(f"{name} 退出码 {process.returncode}，请检查 {log}")
        return log

    def sparse(self, photos: list[dict]) -> str:
        threads = str(self.options["threads"])
        gpu = "0" if self.options["cpu_sfm"] else "1"
        db = ("--database_path", "database.db")
        images = ("--image_path", "images")
        self.command(
            "features",
            "feature_extractor",
            *db,
            *images,
            "--ImageReader.single_camera",
            str(int(self.options["single_camera"])),
            "--FeatureExtraction.max_image_size",
            str(self.options["feature_size"]),
            "--FeatureExtraction.num_threads",
            threads,
            "--FeatureExtraction.use_gpu",
            gpu,
        )
        self.command(
            "matching",
            "exhaustive_matcher",
            *db,
            "--FeatureMatching.num_threads",
            threads,
            "--FeatureMatching.use_gpu",
            gpu,
        )
        sparse = self.output / "sparse"
        sparse.mkdir()
        self.command(
            "mapping",
            "mapper",
            *db,
            *images,
            "--output_path",
            "sparse",
            "--Mapper.num_threads",
            threads,
            "--Mapper.random_seed",
            "0",
        )
        sources = {item["image"]: item["source"] for item in photos}
        models = []
        for model in sorted(sparse.iterdir()):
            if not model.is_dir() or not (model / "images.bin").is_file():
                continue
            folder = self.output / "models" / model.name
            folder.mkdir(parents=True)
            self.command(
                f"export_{model.name}",
                "model_converter",
                "--input_path",
                f"sparse/{model.name}",
                "--output_path",
                f"models/{model.name}",
                "--output_type",
                "TXT",
            )
            models.append(describe_model(folder, sources))
        self.report["models"] = models
        best = choose_model(models)
        self.report["selected_model"] = best["model"]
        self.save()
        return best["model"]

    def dense(self, model: str) -> None:
        (self.output / "dense").mkdir()
        self.command(
            "undistort",
            "image_undistorter",
            "--image_path",
            "images",
            "--input_path",
            f"sparse/{model}",
            "--output_path",
            "dense",
            "--output_type",
            "COLMAP",
            "--max_image_size",
            str(self.options["dense_size"]),
            "--num_threads",
            str(self.options["threads"]),
        )
        workspace = ("--workspace_path", "dense", "--workspace_format", "COLMAP")
        self.command(
            "stereo",
            "patch_match_stereo",
            *workspace,
            "--PatchMatchStereo.geom_consistency",
            "1",
            "--PatchMatchStereo.num_threads",
            str(self.options["threads"]),
            "--PatchMatchStereo.cache_size",
            "5",
        )
        self.stereo_progress()
        self.command(
            "fusion",
            "stereo_fusion",
            *workspace,
            "--input_type",
            "geometric",
            "--StereoFusion.num_threads",
            str(self.options["threads"]),
            "--StereoFusion.cache_size",
            "5",
            "--output_path",
            "dense/fused.ply",
        )
        cloud = self.output / "dense" / "fused.ply"
        self.report["cloud"] = {
            "path": "dense/fused.ply",
            "points": fused_count(cloud),
            "bytes": cloud.stat().st_size,
            "sha256": sha256(cloud),
        }

    def execute(self, source: Path) -> None:
        prepare_output(source, self.output)
        (self.output / "logs").mkdir()
        try:
            self.save()
            photos = import_photos(
                source,
                self.output / "images",
                self.options["single_camera"],
                self.options["pattern"],
            )
            write_json(self.output / "photos.json", photos)
            self.report["photo_count"] = len(photos)
            version = self.command("version", "-h").read_text(encoding="utf-8", errors="replace")
            banner = next((line for line in version.splitlines() if "COLMAP " in line), None)
            if not banner:
                raise ValueError("未找到 COLMAP 版本，请检查 logs/version.log")
            self.report["colmap"] = banner
            self.report["colmap_sha256"] = sha256(self.executable)
            model = self.sparse(photos)
            if not self.options["sparse_only"]:
                self.dense(model)
            self.report["status"] = "sparse_only" if self.options["sparse_only"] else "completed"
        except (Exception, KeyboardInterrupt) as exc:
            self.report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.report["finished_utc"] = utc_now()
            self.report["peak_rss_bytes"] = max(
                (step["peak_rss_bytes"] for step in self.report["steps"]), default=0
            )
            self.report["bytes_excluding_run_json"] = sum(
                p.stat().st_size
                for p in self.output.rglob("*")
                if p.is_file() and p.name != "run.json"
            )
            self.save()
