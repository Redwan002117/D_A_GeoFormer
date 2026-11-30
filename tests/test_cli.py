"""Tests for the ``geoformer`` operator CLI (no network, no training)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from geoformer import cli


def test_flag_value_accepts_both_spellings():
    assert cli.flag_value(["--epochs", "20"], "--epochs") == "20"
    assert cli.flag_value(["--epochs=20"], "--epochs") == "20"
    assert cli.flag_value(["--other", "x"], "--epochs") is None
    assert cli.flag_value(["--epochs"], "--epochs") is None


def test_build_train_argv_preset_then_extra_and_upload():
    argv = cli.build_train_argv("gpu", ["--epochs", "20"], python="py")
    assert argv[0] == "py"
    assert argv[1].endswith("train.py")
    assert "--amp" in argv
    assert "--pretrained-backbone" in argv
    # User flags come last so argparse's last-wins behaviour overrides the preset.
    assert argv[-3:] == ["--upload-artifacts", "--epochs", "20"]


def test_build_train_argv_can_disable_upload():
    argv = cli.build_train_argv("local", [], upload=False, python="py")
    assert "--upload-artifacts" not in argv


def test_build_data_argv_defaults_to_all_aois_and_full_dataset():
    argv = cli.build_data_argv(python="py")
    assert argv[0] == "py"
    assert argv[1].endswith("prepare_real_data.py")
    assert cli.flag_value(argv, "--aoi") == "all"
    assert cli.flag_value(argv, "--n-tiles") == "599"
    assert cli.flag_value(argv, "--out-dir") == "real_sn8_dataset_full"


def test_build_data_argv_keeps_explicit_values():
    argv = cli.build_data_argv(["--aoi", "Germany_Training_Public", "--n-tiles", "8"], python="py")
    assert cli.flag_value(argv, "--aoi") == "Germany_Training_Public"
    assert cli.flag_value(argv, "--n-tiles") == "8"


def test_parser_forwards_unknown_flags_to_the_wrapped_script():
    args, extra = cli.build_parser().parse_known_args(
        ["train", "--preset", "gpu", "--epochs", "20", "--resume", "checkpoints/last.pt"]
    )
    assert args.command == "train"
    assert args.preset == "gpu"
    assert extra == ["--epochs", "20", "--resume", "checkpoints/last.pt"]


def test_parser_keeps_cli_only_flags_out_of_extra():
    args, extra = cli.build_parser().parse_known_args(["up", "--dry-run", "--skip-data"])
    assert args.command == "up"
    assert args.dry_run is True
    assert args.skip_data is True
    assert extra == []


def test_collect_checks_reports_missing_data_and_credentials(tmp_path, monkeypatch):
    # A fake checkout: the file checks and disk check must run against tmp_path,
    # not the real repository.
    for rel in ("train.py", "model.py", "requirements.txt", "dashboard/dashboard_server.py"):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "index.json").write_text(json.dumps([1, 2]), encoding="utf-8")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "best.pt").write_bytes(b"x")

    monkeypatch.setattr(cli, "BASE_DIR", tmp_path)
    monkeypatch.setattr(cli, "_cuda", lambda: (True, "torch fake on Fake GPU"))
    monkeypatch.setattr("db.env.database_url", lambda: None)
    monkeypatch.setattr("db.storage.blob_enabled", lambda: False)

    checks = cli.collect_checks("data", online=False, require_cuda=False)
    by_name = {c.name: c for c in checks}

    assert by_name["Repository"].status == "ok"
    assert by_name["Dataset"].status == "ok"
    assert "2 tiles" in by_name["Dataset"].detail
    assert by_name["Checkpoint"].status == "ok"
    assert by_name["Database"].status == "warn"
    assert by_name["Object storage"].status == "warn"
    assert by_name["PyTorch / CUDA"].status == "ok"


def test_collect_checks_require_cuda_turns_cpu_into_failure(tmp_path, monkeypatch):
    for rel in ("train.py", "model.py", "requirements.txt", "dashboard/dashboard_server.py"):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")

    monkeypatch.setattr(cli, "BASE_DIR", tmp_path)
    monkeypatch.setattr(cli, "_cuda", lambda: (False, "torch 2.0 (CPU only)"))
    monkeypatch.setattr("db.env.database_url", lambda: None)
    monkeypatch.setattr("db.storage.blob_enabled", lambda: False)

    checks = {c.name: c for c in cli.collect_checks("data", online=False, require_cuda=True)}
    assert checks["PyTorch / CUDA"].status == "fail"


def test_main_dispatches_to_the_selected_subcommand(monkeypatch):
    seen = {}

    def fake_doctor(args, extra):
        seen["command"] = "doctor"
        seen["online"] = args.online
        return 0

    monkeypatch.setattr(cli, "cmd_doctor", fake_doctor)
    assert cli.main(["doctor", "--online"]) == 0
    assert seen == {"command": "doctor", "online": True}


def test_module_can_be_run_as_a_script():
    # `python -m geoformer --version` is the no-install entrypoint the bootstrap
    # script and dashboard cheat-sheet point at.
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "geoformer", "--version"],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    assert "geoformer 0.1.0" in result.stdout
