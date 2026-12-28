import os
from pathlib import Path

import pytest

from scripts.build_models import publish_staged_artifacts


def test_staged_artifact_publish_rolls_back_on_install_error(tmp_path, monkeypatch):
    staged_dir = tmp_path / "staged"
    target_dir = tmp_path / "current"
    backup_dir = tmp_path / "backups"
    staged_dir.mkdir()
    target_dir.mkdir()

    staged_one = staged_dir / "one"
    staged_two = staged_dir / "two"
    target_one = target_dir / "one"
    target_two = target_dir / "two"
    staged_one.write_text("new one", encoding="utf-8")
    staged_two.write_text("new two", encoding="utf-8")
    target_one.write_text("old one", encoding="utf-8")
    target_two.write_text("old two", encoding="utf-8")

    actual_replace = os.replace
    fail_once = True

    def fail_second_install(source, destination):
        nonlocal fail_once
        if Path(source) == staged_two and fail_once:
            fail_once = False
            raise OSError("simulated install failure")
        return actual_replace(source, destination)

    monkeypatch.setattr("scripts.build_models.os.replace", fail_second_install)
    with pytest.raises(OSError, match="simulated install failure"):
        publish_staged_artifacts(
            [(staged_one, target_one), (staged_two, target_two)],
            backup_dir,
        )

    assert target_one.read_text(encoding="utf-8") == "old one"
    assert target_two.read_text(encoding="utf-8") == "old two"
