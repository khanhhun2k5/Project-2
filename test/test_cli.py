"""CLI ``python -m src``: cờ, RunSettings, thư mục ra của chế độ quick."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src import cli, config
from src.core import logging as core_logging
from src.core.settings import RunSettings


@pytest.fixture
def restore_run(tmp_path, monkeypatch):
    saved = replace(config.RUN)
    monkeypatch.setattr(config, "QUICK_ROOT", tmp_path / "_quick")
    yield
    cli.apply_settings(saved)
    for handler in list(core_logging.get_logger().handlers):
        core_logging.get_logger().removeHandler(handler)
        handler.close()


def test_help_lists_every_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["ease", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--n-jobs", "--reps", "--bench-reps", "--quick", "--no-cache", "--log-level"):
        assert flag in out


def test_defaults():
    assert cli.parse_args(["eda"]) == ("eda", RunSettings(), "INFO")


def test_parse_n_jobs_and_quick():
    command, settings, level = cli.parse_args(["ease", "--n-jobs", "2", "--quick"])
    assert command == "ease" and level == "INFO"
    assert settings == RunSettings(n_jobs=2, cache=True, quick=True, n_reps=3, bench_reps=2)


def test_explicit_reps_override_quick_and_no_cache():
    _, settings, _ = cli.parse_args(["all", "--quick", "--reps", "7", "--bench-reps", "5", "--no-cache"])
    assert (settings.n_reps, settings.bench_reps, settings.cache, settings.quick) == (7, 5, False, True)


@pytest.mark.parametrize("argv", [[], ["unknown"], ["eda", "--n-jobs", "0"], ["eda", "--log-level", "LOUD"]])
def test_invalid_arguments_exit_with_error(argv):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(argv)
    assert exc.value.code == 2


def test_quick_reports_go_to_quick_root_only(restore_run):
    real = config.report_dirs("ease")
    assert real == (config.REPORT_FIGURE_EASE, config.REPORT_PDF_EASE, config.REPORT_TABLE_EASE)
    config.RUN.quick = True
    quick = config.report_dirs("ease")
    assert all(config.QUICK_ROOT in d.parents for d in quick)
    assert not any(config.ROOT / "report" / "table" in d.parents for d in quick)
    assert config.report_dirs("eda")[2] == config.QUICK_ROOT / "table" / "eda"
    assert config.log_dir() == config.QUICK_ROOT / "logs"


def test_main_runs_both_pipelines_and_writes_timings(restore_run, monkeypatch, capsys):
    import src.eda
    import src.ease
    calls = []
    monkeypatch.setattr(src.eda, "run_all", lambda: calls.append("eda") or Path("eda.pdf"))
    monkeypatch.setattr(src.ease, "run_all",
                        lambda n_reps, bench_reps: calls.append(("ease", n_reps, bench_reps)) or Path("ease.pdf"))
    assert cli.main(["all", "--quick", "--n-jobs", "3"]) == 0
    assert calls == ["eda", ("ease", 3, 2)]
    assert config.RUN.n_jobs == 3 and config.RUN.quick
    assert (config.QUICK_ROOT / "logs" / "timings_all.csv").exists()
    assert (config.QUICK_ROOT / "logs" / "all.log").exists()


def test_legacy_entry_points_forward_flags(restore_run, monkeypatch):
    from src import run_ease
    seen = []
    monkeypatch.setattr(run_ease, "cli_main", lambda argv: seen.append(argv) or 0)
    monkeypatch.setattr("sys.argv", ["run_ease", "--reps", "5"])
    assert run_ease.main() == 0
    assert seen == [["ease", "--reps", "5"]]
