"""Google Colab/Drive cache helpers for project data and generated artifacts."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

DRIVE_PROJECT_DIR = Path("/content/drive/MyDrive/DoAnCuoiKy-NLP")
SYNC_DIRS = ("data", "configs", "saved_models", "checkpoints", "outputs", "assets")


def is_colab() -> bool:
    return "google.colab" in __import__("sys").modules


def find_project_root(start: str | Path | None = None) -> Path:
    """Find a checkout by locating its src/ directory; default to this file's repo."""
    here = Path(start or Path.cwd()).resolve()
    candidates = [here, *here.parents, Path(__file__).resolve().parent.parent]
    for candidate in candidates:
        if (candidate / "src").is_dir():
            return candidate
    return Path(__file__).resolve().parent.parent


def mount_drive() -> bool:
    if not is_colab():
        return False
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive", force_remount=False)
    return DRIVE_PROJECT_DIR.parent.exists()


def _copy_missing(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    if source.is_file():
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        return
    for item in source.rglob("*"):
        if item.is_file():
            target = destination / item.relative_to(source)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)


def sync_to_drive(project_root: str | Path | None = None, paths: tuple[str, ...] | list[str] | None = None) -> None:
    """Merge selected local project artifacts into the mounted Drive project folder."""
    if not is_colab():
        return
    if not DRIVE_PROJECT_DIR.parent.exists():
        mount_drive()
    if not DRIVE_PROJECT_DIR.parent.exists():
        return
    root = Path(project_root).resolve() if project_root else find_project_root()
    DRIVE_PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    for relative in paths or SYNC_DIRS:
        source = root / relative
        if source.exists():
            target = DRIVE_PROJECT_DIR / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
            else:
                shutil.copy2(source, target)


def prepare_colab(project_root: str | Path | None = None) -> Path:
    """Mount Drive and restore missing cached project artifacts into the checkout."""
    root = Path(project_root).resolve() if project_root else find_project_root()
    if not is_colab():
        return root
    mount_drive()
    for relative in SYNC_DIRS:
        _copy_missing(DRIVE_PROJECT_DIR / relative, root / relative)
    return root
