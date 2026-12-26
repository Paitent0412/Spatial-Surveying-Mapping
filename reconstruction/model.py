"""Read COLMAP's exported text model and verify its binary fused point cloud."""

import math
from pathlib import Path
from statistics import fmean
from struct import Struct


def read_poses(path: Path) -> dict[str, dict]:
    """Read pairs of rows. An empty observation row is still a row."""
    poses = {}
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split(maxsplit=9)
            observations = next(stream, None)
            if len(fields) != 10 or observations is None:
                raise ValueError(f"位姿记录不完整 {path}")
            name = fields[9].strip()
            image_id = int(fields[0])
            values = list(map(float, fields[1:8]))
            coords = observations.split()
            if (
                not name
                or image_id in ids
                or name in poses
                or not all(map(math.isfinite, values))
                or abs(math.hypot(*values[:4]) - 1) > 1e-5
                or len(coords) % 3
            ):
                raise ValueError(f"位姿或观测异常 {name}")
            ids.add(image_id)
            poses[name] = {
                "image_id": image_id,
                "camera_id": int(fields[8]),
                "q_wxyz": values[:4],
                "t": values[4:],
                "observations": sum(p != "-1" for p in coords[2::3]),
            }
    return poses


def describe_model(folder: Path, sources: dict[str, str]) -> dict:
    poses = read_poses(folder / "images.txt")
    if unknown := poses.keys() - sources.keys():
        raise ValueError(f"位姿引用了未知照片 {sorted(unknown)}")
    errors = []
    with (folder / "points3D.txt").open(encoding="utf-8") as stream:
        for row in stream:
            if row.startswith("#") or not row.strip():
                continue
            fields = row.split(maxsplit=8)
            if len(fields) != 9 or not all(math.isfinite(float(v)) for v in fields[1:4]):
                raise ValueError(f"稀疏点记录异常 {folder}")
            error = float(fields[7])
            if not math.isfinite(error) or error < 0:
                raise ValueError(f"重投影误差异常 {folder}")
            errors.append(error)
    return {
        "model": folder.name,
        "registered": len(poses),
        "missing": [sources[k] for k in sorted(sources.keys() - poses.keys())],
        "points": len(errors),
        "mean_error_px": fmean(errors) if errors else None,
        "poses": poses,
    }


def choose_model(models: list[dict]) -> dict:
    valid = [m for m in models if m["registered"] >= 2 and m["points"] > 0]
    if not valid:
        raise ValueError("没有包含多个已注册视角和稀疏点的重建，请核查匹配日志与拍摄重叠")
    return max(valid, key=lambda m: (m["registered"], m["points"]))


def fused_count(path: Path) -> int:
    """Check the vertex-only, fixed-stride binary PLY written by stereo_fusion."""
    sizes = {"float": 4, "float32": 4, "uchar": 1, "uint8": 1}
    properties = {}
    count = None
    with path.open("rb") as stream:
        if (
            stream.readline(100).strip() != b"ply"
            or stream.readline(100).strip() != b"format binary_little_endian 1.0"
        ):
            raise ValueError(f"不是预期的 COLMAP 二进制 PLY {path}")
        while True:
            fields = stream.readline(4096).decode("ascii").split()
            if fields == ["end_header"]:
                break
            if not fields or stream.tell() > 65536:
                raise ValueError(f"PLY 头缺失或损坏 {path}")
            if fields[0] == "comment":
                continue
            if fields[:2] == ["element", "vertex"] and len(fields) == 3 and count is None:
                count = int(fields[2])
            elif (
                fields[0] == "property"
                and len(fields) == 3
                and count is not None
                and fields[1] in sizes
                and fields[2] not in properties
            ):
                properties[fields[2]] = sizes[fields[1]]
            else:
                raise ValueError(f"不支持的 PLY 布局 {fields}")
        if not count or count < 1 or any(properties.get(k) != 4 for k in "xyz"):
            raise ValueError(f"点云为空或无三维坐标 {path}")
        # Read just XYZ from each vertex. Preserve the declared stride, including color and normals.
        vertex = Struct(
            "<" + "".join("f" if k in {"x", "y", "z"} else f"{n}x" for k, n in properties.items())
        )
        if path.stat().st_size != stream.tell() + count * vertex.size:
            raise ValueError(f"PLY 字节数与头部不符 {path}")
        block = max(1, (1 << 20) // vertex.size)
        for start in range(0, count, block):
            size = min(block, count - start) * vertex.size
            data = stream.read(size)
            if len(data) != size:
                raise ValueError(f"PLY 顶点数据不完整 {path}")
            for number, xyz in enumerate(vertex.iter_unpack(data), start + 1):
                if not all(map(math.isfinite, xyz)):
                    raise ValueError(f"稠密点云第 {number} 个点的坐标异常 {path}")
        return count
