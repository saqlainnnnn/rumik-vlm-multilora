"""CPU tests enforcing valid Jupyter schema and zero business logic in thin Colab notebooks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _discover_notebooks() -> list[Path]:
    return sorted(NOTEBOOKS_DIR.glob("*.ipynb"))


def _strip_notebook_magics(source: str) -> str:
    """Drop IPython bang/magic lines (including backslash continuations) before AST parsing."""
    cleaned: list[str] = []
    skip_continuation = False
    for line in source.splitlines():
        stripped = line.strip()
        if skip_continuation:
            skip_continuation = stripped.endswith("\\")
            continue
        if stripped.startswith(("!", "%")):
            skip_continuation = stripped.endswith("\\")
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def test_phase0_gate_notebook_exists() -> None:
    gate_nb = NOTEBOOKS_DIR / "01_gate_vllm_lora_check.ipynb"
    assert gate_nb.exists(), "Expected thin Colab Phase 0 gate notebook"


@pytest.mark.parametrize("notebook_path", _discover_notebooks(), ids=lambda p: p.name)
def test_notebook_is_valid_and_contains_zero_business_logic(notebook_path: Path) -> None:
    raw = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert raw.get("nbformat", 0) >= 4
    cells = raw.get("cells")
    assert isinstance(cells, list) and len(cells) > 0

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source_lines = cell.get("source", [])
        source = "".join(source_lines) if isinstance(source_lines, list) else str(source_lines)
        python_only = _strip_notebook_magics(source)
        if not python_only.strip():
            continue
        tree = ast.parse(python_only, filename=f"{notebook_path.name}:cell[{idx}]")
        for node in ast.walk(tree):
            assert not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ), (
                f"Business logic found in {notebook_path.name} cell {idx}: "
                "notebooks must remain thin Colab launchers only."
            )
