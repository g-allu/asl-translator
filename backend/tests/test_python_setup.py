"""Checks for Python version handling in run.py."""

from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import pytest

from backend import app as app_module

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('minor', [12, 13, 14])
def test_runner_accepts_supported_python_versions(monkeypatch, minor):
    main = Mock()
    monkeypatch.setattr(app_module, 'main', main)
    monkeypatch.setattr(sys, 'version_info', (3, minor, 0))
    runpy.run_path(str(ROOT / 'run.py'), run_name='__main__')
    main.assert_called_once_with()


def test_runner_explains_dependency_minimum(monkeypatch):
    monkeypatch.setattr(sys, 'version_info', (3, 11, 0))
    with pytest.raises(SystemExit, match='3.12 or newer'):
        runpy.run_path(str(ROOT / 'run.py'), run_name='__main__')
