"""Prepare byte-for-byte photo copies with portable names for COLMAP."""

import hashlib
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

from PIL import Image


def prepare_output(source: Path, output: Path) -> None:
    """Never merge runs, write into original data or recurse into our copies."""
    source, output = source.resolve(), output.resolve()
    root = Path(__file__).resolve().parents[1] / "Workflow"
    if root.is_symlink() or root.resolve() != root or not output.is_relative_to(root):
        raise ValueError("输出必须在项目的 Workflow 目录内")
    if output == root or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("输入和输出目录不能相同或互相包含")
    if not source.is_dir():
        raise ValueError(f"找不到照片目录 {source}")
    output.mkdir(parents=True, exist_ok=False)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _metadata(path: Path) -> dict:
    with Image.open(path) as photo:
        if photo.format not in ("JPEG", "PNG") or getattr(photo, "n_frames", 1) != 1:
            raise ValueError("仅支持单帧 JPEG 或 PNG")
        photo.load()  # Decode now to identify the failing image before mapping.
        tags = photo.getexif()
        detail = tags.get_ifd(0x8769)
        return {
            "size": list(photo.size),
            "format": photo.format,
            "mode": photo.mode,
            "camera": str(tags.get(272, "")).strip() or None,
            "lens": str(detail.get(42036, "")).strip() or None,
            "focal_mm": str(detail[37386]) if 37386 in detail else None,
            "digital_zoom": str(detail[41988]) if 41988 in detail else None,
            "exposure_mode": detail.get(41986),
            "orientation": tags.get(274),
        }


def import_photos(
    source: Path, images: Path, single_camera: bool, pattern: str = "*"
) -> list[dict]:
    """Keep original relative paths in the manifest, never in CLI arguments."""
    images.mkdir()
    photos = []
    seen = {}
    intrinsics = set()
    for path in sorted(source.rglob("*")):
        if not fnmatchcase(path.name.lower(), pattern.lower()):
            continue
        name = path.relative_to(source).as_posix()
        if not path.resolve().is_relative_to(source):
            raise ValueError(f"照片目录包含指向外部的文件 {name}")
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"请将非 JPEG/PNG 文件移出输入副本或另选纯照片目录 {name}")
        try:
            meta = _metadata(path)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"无法导入 {name}，{exc}") from exc
        intrinsics.add(
            (
                tuple(meta["size"]),
                meta["camera"],
                meta["lens"],
                meta["focal_mm"],
                meta["digital_zoom"],
            )
        )
        if single_camera and len(intrinsics) > 1:
            raise ValueError(
                f"{name} 的尺寸、相机、焦距或变焦信息不一致，请分组或取消 --single-camera"
            )
        digest = sha256(path)
        if digest in seen:
            raise ValueError(f"完全重复的照片 {name} 与 {seen[digest]}")
        seen[digest] = name
        suffix = ".jpg" if meta["format"] == "JPEG" else ".png"
        target = images / f"{len(photos) + 1:06d}{suffix}"
        shutil.copyfile(path, target)
        if sha256(target) != digest:
            raise OSError(f"副本校验失败 {name}")
        photos.append(
            {
                "source": name,
                "image": target.name,
                "sha256": digest,
                "bytes": target.stat().st_size,
                **meta,
            }
        )
    if len(photos) < 2:
        raise ValueError("至少需要两张不同视角的照片")
    return photos
