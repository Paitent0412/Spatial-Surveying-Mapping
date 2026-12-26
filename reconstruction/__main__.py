"""Offline photo importer and COLMAP reconstruction CLI."""

import argparse
import shutil
from pathlib import Path

from .runner import Run


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("参数需为正整数")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="离线照片重建，结果未定尺度",
        epilog="同一镜头和焦距可选用 @reconstruction/fixed-lens.args，每行一个参数。",
        allow_abbrev=False,
        fromfile_prefix_chars="@",
    )
    parser.add_argument("--images", type=Path, required=True, help="JPEG/PNG 纯照片目录")
    parser.add_argument("--output", type=Path, required=True, help="Workflow 下一个尚不存在的目录")
    parser.add_argument("--colmap", default="colmap", help="COLMAP 原生可执行文件路径")
    parser.add_argument("--pattern", default="*", help="仅选文件名匹配此通配符的照片，例如 *.png")
    parser.add_argument(
        "--single-camera", action="store_true", help="仅在固定镜头、焦距及画幅时共用内参"
    )
    parser.add_argument("--feature-size", type=positive, default=2400, help="提取特征时最长边像素")
    parser.add_argument("--dense-size", type=positive, default=1600, help="稠密重建时最长边像素")
    parser.add_argument("--threads", type=positive, default=8, help="计算线程数")
    parser.add_argument("--cpu-sfm", action="store_true", help="用 CPU 提取和匹配特征")
    parser.add_argument("--sparse-only", action="store_true", help="只输出稀疏模型与位姿")
    return parser


def main() -> None:
    parser = build_parser()
    args = vars(parser.parse_args())
    binary = shutil.which(args.pop("colmap"))
    if not binary or Path(binary).suffix.lower() in {".bat", ".cmd"}:
        parser.error("找不到 COLMAP 原生可执行文件，请用 --colmap 指定 colmap.exe")
    source = args.pop("images").resolve()
    output = args.pop("output").resolve()
    run = Run(Path(binary).resolve(), output, args)
    try:
        run.execute(source)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"重建中止，{exc}\n")
    best = next(m for m in run.report["models"] if m["model"] == run.report["selected_model"])
    print(
        f"主模型 {best['model']} 已注册 {best['registered']}/{run.report['photo_count']}，"
        f"稀疏点 {best['points']}，稠密点 {run.report.get('cloud', {}).get('points', '未执行')}。"
        f"结果未定尺度。详见 {output / 'run.json'}"
    )
    if best["missing"]:
        print("主模型未注册的原图", *best["missing"], sep="\n")


if __name__ == "__main__":
    main()
