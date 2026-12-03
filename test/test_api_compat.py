"""API công khai của ``src.pipeline`` và ``src.pipeline_ease`` (notebook dùng) không được mất hay đổi chữ ký."""
from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path

import pytest

SNAPSHOT = json.loads((Path(__file__).parent / "data" / "api_snapshot.json").read_text(encoding="utf-8"))
MODULES = sorted(SNAPSHOT)


@pytest.mark.parametrize("module", MODULES)
def test_all_old_names_still_exported(module):
    mod = importlib.import_module(f"src.{module}")
    missing = [n for n in SNAPSHOT[module]["names"] if n != "annotations" and not hasattr(mod, n)]
    assert not missing


@pytest.mark.parametrize("module", MODULES)
def test_signatures_only_extended_at_the_end(module):
    mod = importlib.import_module(f"src.{module}")
    for name, old in SNAPSHOT[module]["signatures"].items():
        new = [[p.name, "<empty>" if p.default is p.empty else repr(p.default), p.kind.name]
               for p in inspect.signature(getattr(mod, name)).parameters.values()]
        assert new[:len(old)] == old, f"{module}.{name}: chữ ký cũ bị đổi"
        for extra in new[len(old):]:
            assert extra[1] != "<empty>", f"{module}.{name}: tham số mới '{extra[0]}' phải có giá trị mặc định"


@pytest.mark.parametrize("module", MODULES)
def test_step_functions_keep_name_through_decorators(module):
    mod = importlib.import_module(f"src.{module}")
    for name in SNAPSHOT[module]["names"]:
        if name.startswith("step"):
            assert getattr(mod, name).__name__ == name


def test_shims_reexport_the_package_objects():
    import src.eda as eda
    import src.ease as ease
    import src.pipeline as pipeline
    import src.pipeline_ease as pipeline_ease
    for name in ("step4d_tail", "load_processed", "run_tail_detection", "run_all"):
        assert getattr(pipeline, name) is getattr(eda, name)
    for name in ("stepE5_simulation", "consensus_dag", "make_writer", "MAIN_DATASET", "run_all"):
        assert getattr(pipeline_ease, name) is getattr(ease, name)
