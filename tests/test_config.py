from pathlib import Path

from lisbon_pricing import config


def test_project_folders_exist() -> None:
    for folder in (
        config.RAW_DIR,
        config.PROCESSED_DIR,
        config.MODELS_DIR,
        config.FIGURES_DIR,
    ):
        assert folder.is_dir()


def test_snapshots_are_sorted_and_other_entries_ignored(tmp_path: Path) -> None:
    for name in ("2026-09-15", "2025-12-20", "old", "2026-09-15-copy"):
        (tmp_path / name).mkdir()
    (tmp_path / "2026-01-01").write_text("a file, not a folder")

    names = [path.name for path in config.list_snapshots(tmp_path)]

    assert names == ["2025-12-20", "2026-09-15"]
