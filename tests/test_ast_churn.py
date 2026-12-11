"""Unit tests for zarc_code.ast_churn."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import types

import pytest


def _ensure_ast_churn_imported() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        import zarc_code.ast_churn  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "zarc_code.certified_exclusion":
            raise
        pkg_root = repo_root / "zarc_code"
        pkg = types.ModuleType("zarc_code")
        pkg.__path__ = [str(pkg_root)]
        sys.modules["zarc_code"] = pkg
        spec = importlib.util.spec_from_file_location(
            "zarc_code.ast_churn", pkg_root / "ast_churn.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zarc_code.ast_churn"] = mod
        spec.loader.exec_module(mod)


_ensure_ast_churn_imported()

from zarc_code.ast_churn import (  # noqa: E402
    CodeChunk,
    extract_git_commit_churn,
    extract_python_chunks,
    extract_repo_chunks,
)


def _git(repo_dir: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        check=True,
        capture_output=True,
    )


def _commit_all(repo_dir: Path, message: str) -> None:
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", message)


class TestExtractPythonChunks:
    def test_functions_methods_and_decorated_classes(self) -> None:
        source = '''\
def top_fn(x: int) -> int:
    return x + 1


async def async_fn() -> None:
    return None


@lru_cache(maxsize=16)
def cached_fn(n: int) -> int:
    return n * 2


@dataclass
class Config:
    name: str

    def validate(self) -> bool:
        return bool(self.name)

    @classmethod
    def default(cls) -> "Config":
        return cls(name="default")

    class Nested:
        def ping(self) -> str:
            return "pong"
'''
        chunks = extract_python_chunks(source, file_path="pkg/mod.py", repo="demo")
        by_sym = {c.symbol_name: c for c in chunks}

        assert set(by_sym.keys()) == {
            "top_fn",
            "async_fn",
            "cached_fn",
            "Config",
            "Config.validate",
            "Config.default",
            "Config.Nested",
            "Config.Nested.ping",
        }
        assert by_sym["top_fn"].kind == "function_definition"
        assert by_sym["async_fn"].kind == "function_definition"
        assert by_sym["cached_fn"].kind == "decorated_definition"
        assert by_sym["cached_fn"].text.startswith("@lru_cache")
        assert by_sym["Config"].kind == "decorated_definition"
        assert by_sym["Config"].text.startswith("@dataclass")
        assert by_sym["Config.validate"].kind == "function_definition"
        assert by_sym["Config.default"].kind == "decorated_definition"
        assert by_sym["Config.Nested"].kind == "class_definition"
        assert by_sym["Config.Nested.ping"].kind == "function_definition"

        for sym, chunk in by_sym.items():
            assert chunk.key == f"pkg/mod.py::{sym}"
            assert chunk.repo == "demo"
            assert chunk.file_path == "pkg/mod.py"
            assert 1 <= chunk.start_line <= chunk.end_line

    def test_extract_repo_chunks_skips_ignored_dirs(self, tmp_path: Path) -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.py").write_text("def alpha():\n    return 1\n")
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "__pycache__" / "junk.py").write_text("def junk():\n    pass\n")
        (tmp_path / ".venv").mkdir()
        (tmp_path / ".venv" / "site.py").write_text("def venv_fn():\n    pass\n")

        chunks = extract_repo_chunks(tmp_path, repo_name="myrepo")
        assert len(chunks) == 1
        assert chunks[0].key == "src/a.py::alpha"
        assert chunks[0].repo == "myrepo"


class TestGitCommitChurnReplay:
    def _init_temp_repo(self, repo_dir: Path) -> None:
        repo_dir.mkdir(parents=True, exist_ok=True)
        _git(repo_dir, "init")
        _git(repo_dir, "config", "user.name", "Test User")
        _git(repo_dir, "config", "user.email", "test@example.com")

    def test_real_git_commit_churn_replay_matches_head(self, tmp_path: Path) -> None:
        repo_dir = tmp_path / "sample_repo"
        self._init_temp_repo(repo_dir)

        # Commit 0 (base snapshot)
        (repo_dir / "app.py").write_text(
            "def foo():\n    return 1\n\nclass Bar:\n    def run(self):\n        return 'ok'\n"
        )
        (repo_dir / "utils.py").write_text("def helper(x):\n    return x * 2\n")
        _commit_all(repo_dir, "initial commit")

        # Commit 1: modify foo, add baz (Bar and Bar.run only shift lines -> unchanged text)
        (repo_dir / "app.py").write_text(
            "def foo():\n    return 42\n\n\ndef baz():\n    return 99\n\nclass Bar:\n    def run(self):\n        return 'ok'\n"
        )
        _commit_all(repo_dir, "update foo and add baz")

        # Commit 2: add decorated function in extra.py, modify utils.py, add non-py file
        (repo_dir / "extra.py").write_text(
            "@guard\ndef gated():\n    return True\n"
        )
        (repo_dir / "utils.py").write_text("def helper(x):\n    return x * 3\n")
        (repo_dir / "README.md").write_text("# Sample\n")
        _commit_all(repo_dir, "add extra and tweak helper")

        # Commit 3: delete utils.py, add Bar.stop in app.py
        (repo_dir / "utils.py").unlink()
        (repo_dir / "app.py").write_text(
            "def foo():\n    return 42\n\n\ndef baz():\n    return 99\n\nclass Bar:\n    def run(self):\n        return 'ok'\n\n    def stop(self):\n        return 'stopped'\n"
        )
        _commit_all(repo_dir, "delete utils and add Bar.stop")

        base_chunks, deltas = extract_git_commit_churn(
            repo_dir, max_commits=100, min_changed_chunks=1
        )
        assert {c.key for c in base_chunks} == {
            "app.py::foo",
            "app.py::Bar",
            "app.py::Bar.run",
            "utils.py::helper",
        }
        assert len(deltas) == 3

        # Commit 1 assertions
        d1 = deltas[0]
        assert d1.message == "update foo and add baz"
        assert d1.removed_keys == ["app.py::foo"]
        assert {c.key for c in d1.added_chunks} == {"app.py::foo", "app.py::baz"}

        # Commit 2 assertions
        d2 = deltas[1]
        assert d2.message == "add extra and tweak helper"
        assert d2.removed_keys == ["utils.py::helper"]
        assert {c.key for c in d2.added_chunks} == {
            "extra.py::gated",
            "utils.py::helper",
        }

        # Commit 3 assertions
        d3 = deltas[2]
        assert d3.message == "delete utils and add Bar.stop"
        assert set(d3.removed_keys) == {"utils.py::helper", "app.py::Bar"}
        assert {c.key for c in d3.added_chunks} == {"app.py::Bar", "app.py::Bar.stop"}

        # Replay base + deltas and verify exact match with HEAD snapshot
        live: dict[str, CodeChunk] = {c.key: c for c in base_chunks}
        for delta in deltas:
            for k in delta.removed_keys:
                assert k in live
                del live[k]
            for chunk in delta.added_chunks:
                live[chunk.key] = chunk

        head_chunks = {c.key: c for c in extract_repo_chunks(repo_dir)}
        assert set(live.keys()) == set(head_chunks.keys())
        for k, chunk in head_chunks.items():
            assert live[k].text == chunk.text
            assert live[k].kind == chunk.kind

    def test_min_changed_chunks_coalescing_preserves_replay(
        self, tmp_path: Path
    ) -> None:
        repo_dir = tmp_path / "coalesce_repo"
        self._init_temp_repo(repo_dir)

        (repo_dir / "m.py").write_text("def a():\n    return 1\n")
        _commit_all(repo_dir, "c0")

        (repo_dir / "m.py").write_text(
            "def a():\n    return 1\n\ndef b():\n    return 2\n"
        )
        _commit_all(repo_dir, "c1 add b (1 chunk)")

        (repo_dir / "m.py").write_text(
            "def a():\n    return 1\n\ndef b():\n    return 20\n\ndef c():\n    return 3\n"
        )
        _commit_all(repo_dir, "c2 modify b and add c")

        base_chunks, deltas = extract_git_commit_churn(
            repo_dir, max_commits=50, min_changed_chunks=2
        )
        assert len(deltas) == 1
        assert deltas[0].removed_keys == []
        assert {c.key for c in deltas[0].added_chunks} == {"m.py::b", "m.py::c"}

        live = {c.key: c for c in base_chunks}
        for delta in deltas:
            for k in delta.removed_keys:
                del live[k]
            for ch in delta.added_chunks:
                live[ch.key] = ch

        head_chunks = {c.key: c for c in extract_repo_chunks(repo_dir)}
        assert set(live.keys()) == set(head_chunks.keys())
        for k, ch in head_chunks.items():
            assert live[k].text == ch.text
