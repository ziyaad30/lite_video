"""Static architecture checks for the reusable pipeline package.

These checks run without model assets, CUDA, or importing heavyweight modules.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINES = ROOT / "pipelines"


def _python_files():
    return sorted(PIPELINES.rglob("*.py"))


def test_pipeline_package_does_not_import_engine():
    violations = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "engine" or alias.name.startswith("engine."):
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "engine" or module.startswith("engine."):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: from {module}")
    assert not violations, "\n".join(violations)


def test_pipeline_package_has_no_wildcard_imports():
    violations = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, "\n".join(violations)


def test_t2v_and_i2v_have_independent_public_entry_points():
    t2v = ast.parse((PIPELINES / "t2v_pipeline.py").read_text(encoding="utf-8"))
    i2v = ast.parse((PIPELINES / "i2v_pipeline.py").read_text(encoding="utf-8"))
    t2v_classes = {node.name for node in t2v.body if isinstance(node, ast.ClassDef)}
    i2v_classes = {node.name for node in i2v.body if isinstance(node, ast.ClassDef)}
    assert "T2VPipeline" in t2v_classes
    assert "I2VPipeline" in i2v_classes
    assert any(isinstance(node, ast.FunctionDef) and node.name == "_execute" for node in t2v.body)
    assert any(isinstance(node, ast.ImportFrom) and node.module == "pipelines.runtime.i2v_core" for node in i2v.body)


def test_pipeline_cores_do_not_delegate_to_each_other():
    for name in ("t2v_pipeline.py", "i2v_pipeline.py"):
        tree = ast.parse((PIPELINES / name).read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
        assert not any(module in {"pipelines.t2v_pipeline", "pipelines.i2v_pipeline"} for module in imported)


def test_public_pipelines_expose_in_memory_outputs_and_no_module_global_mutation():
    for name in ("t2v_pipeline.py", "i2v_pipeline.py"):
        source = (PIPELINES / name).read_text(encoding="utf-8")
        tree = ast.parse(source)
        assert 'output_type="np"' in source
        assert "return_dict" in source
        assert not any(isinstance(node, ast.Global) for node in ast.walk(tree))
