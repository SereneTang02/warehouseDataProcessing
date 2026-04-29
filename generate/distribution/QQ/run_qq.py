from __future__ import annotations

from pathlib import Path


def find_project_root(start_path: Path) -> Path:
    """从当前脚本位置向上查找项目根目录（优先同时包含 Activity/ 与 doc/ 的目录）。"""
    start_dir = start_path if start_path.is_dir() else start_path.parent
    for candidate in [start_dir, *start_dir.parents]:
        if (candidate / "Activity").exists() and (candidate / "doc").exists():
            return candidate
    for candidate in [start_dir, *start_dir.parents]:
        if (candidate / "Activity").exists():
            return candidate
    return start_dir


def ensure_activity_qq_placeholders(project_root: Path) -> int:
    """为每个活动创建 QQ 输出文件夹，并写入空的占位 txt 文件。"""
    activity_root = project_root / "Activity"
    scan_root = activity_root if activity_root.exists() else project_root
    excel_files = sorted([p for p in scan_root.glob("*/*.xlsx") if not p.name.startswith("~$")])

    processed = 0
    for excel_path in excel_files:
        activity_dir = excel_path.parent
        out_dir = activity_dir / "QQ"
        out_dir.mkdir(parents=True, exist_ok=True)
        placeholder = out_dir / "qq_summary.txt"
        if not placeholder.exists():
            placeholder.write_text("", encoding="utf-8")
        processed += 1
    return processed


def main() -> None:
    """创建 QQ 目录结构与占位文件（不做计算、不出图）。"""
    project_root = find_project_root(Path(__file__).resolve())
    processed = ensure_activity_qq_placeholders(project_root)
    print(f"processed={processed}")
    print("failed=0")


if __name__ == "__main__":
    main()
