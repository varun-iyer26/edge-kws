"""Scaffold checks: the package imports, hashing is canonical, seeding is reproducible."""

from pathlib import Path

import numpy as np
import pytest

import kws
from kws.utils import canonical_json, config_hash, repo_root, seed_everything

REQUIRED_DIRS = ["src/kws", "scripts", "slurm", "tests", "results", "figures", "report", "docs"]


def test_package_has_version():
    assert kws.__version__


def test_repository_layout():
    root = repo_root()
    missing = [d for d in REQUIRED_DIRS if not (root / d).is_dir()]
    assert not missing, f"missing directories: {missing}"
    assert (root / "CLAUDE.md").is_file()
    assert (root / "NOTES.md").is_file()


def test_config_hash_ignores_key_order():
    a = {"lr": 1e-3, "model": {"width": 64, "depth": 4}, "seed": 0}
    b = {"seed": 0, "model": {"depth": 4, "width": 64}, "lr": 1e-3}
    assert canonical_json(a) == canonical_json(b)
    assert config_hash(a) == config_hash(b)
    assert len(config_hash(a)) == 12


def test_config_hash_changes_with_values():
    a = {"lr": 1e-3, "seed": 0}
    b = {"lr": 1e-3, "seed": 1}
    assert config_hash(a) != config_hash(b)


def test_seed_everything_reproduces_numpy_and_torch():
    torch = pytest.importorskip("torch")
    seed_everything(123)
    x1 = np.random.rand(5)
    t1 = torch.rand(5)
    seed_everything(123)
    x2 = np.random.rand(5)
    t2 = torch.rand(5)
    assert np.array_equal(x1, x2)
    assert torch.equal(t1, t2)


def test_repo_root_is_a_directory():
    assert isinstance(repo_root(), Path)
    assert (repo_root() / "src" / "kws" / "__init__.py").is_file()
