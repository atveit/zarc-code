"""Tree-sitter Python AST chunker and real git-history churn replay engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import tree_sitter
import tree_sitter_python

_PY_LANGUAGE = tree_sitter.Language(tree_sitter_python.language())

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "build",
        "dist",
        ".tox",
        ".eggs",
    }
)


@dataclass(frozen=True, slots=True)
class CodeChunk:
    """Single AST-extracted Python function, class, or decorated definition."""

    key: str
    repo: str
    file_path: str
    symbol_name: str
    kind: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True, slots=True)
class CommitDelta:
    """Chunk-level additions and removals produced by a single git commit."""

    commit_hash: str
    message: str
    removed_keys: list[str]
    added_chunks: list[CodeChunk]


def _make_parser() -> tree_sitter.Parser:
    return tree_sitter.Parser(_PY_LANGUAGE)


def _node_name(node: tree_sitter.Node) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is None or name_node.text is None:
        return None
    return name_node.text.decode("utf-8", errors="replace")


def extract_python_chunks(
    source: str | bytes,
    file_path: str = "<memory>",
    repo: str = "",
    parser: tree_sitter.Parser | None = None,
) -> list[CodeChunk]:
    """Extract function, decorated, and class AST chunks from Python source."""
    src_bytes = source.encode("utf-8") if isinstance(source, str) else source
    ts_parser = parser or _make_parser()
    tree = ts_parser.parse(src_bytes)
    chunks: list[CodeChunk] = []

    def _emit(node: tree_sitter.Node, symbol_name: str, kind: str) -> None:
        text = src_bytes[node.start_byte : node.end_byte].decode(
            "utf-8", errors="replace"
        )
        chunks.append(
            CodeChunk(
                key=f"{file_path}::{symbol_name}",
                repo=repo,
                file_path=file_path,
                symbol_name=symbol_name,
                kind=kind,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                text=text,
            )
        )

    def _walk(node: tree_sitter.Node, scope: tuple[str, ...]) -> None:
        for child in node.children:
            ctype = child.type
            if ctype == "decorated_definition":
                inner = child.child_by_field_name("definition")
                if inner is not None and inner.type in (
                    "function_definition",
                    "class_definition",
                ):
                    name = _node_name(inner)
                    if name:
                        qual = ".".join((*scope, name))
                        _emit(child, qual, "decorated_definition")
                        if inner.type == "class_definition":
                            body = inner.child_by_field_name("body")
                            if body is not None:
                                _walk(body, (*scope, name))
                    continue
                _walk(child, scope)
            elif ctype == "function_definition":
                name = _node_name(child)
                if name:
                    qual = ".".join((*scope, name))
                    _emit(child, qual, "function_definition")
            elif ctype == "class_definition":
                name = _node_name(child)
                if name:
                    qual = ".".join((*scope, name))
                    _emit(child, qual, "class_definition")
                    body = child.child_by_field_name("body")
                    if body is not None:
                        _walk(body, (*scope, name))
            else:
                _walk(child, scope)

    _walk(tree.root_node, ())
    return chunks


def extract_repo_chunks(
    repo_path: str | Path,
    repo_name: str | None = None,
) -> list[CodeChunk]:
    """Extract Python AST chunks across all `.py` files in a local repository."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {root}")
    repo = repo_name if repo_name is not None else root.name
    parser = _make_parser()
    chunks: list[CodeChunk] = []

    py_files: list[Path] = []
    for path in root.rglob("*.py"):
        if any(part in _SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.is_file():
            py_files.append(path)
    py_files.sort()

    for file_path in py_files:
        rel_path = file_path.relative_to(root).as_posix()
        try:
            src_bytes = file_path.read_bytes()
        except OSError:
            continue
        chunks.extend(
            extract_python_chunks(
                src_bytes, file_path=rel_path, repo=repo, parser=parser
            )
        )
    return chunks


def _run_git(repo_root: Path, args: list[str]) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _batch_read_blobs(
    repo_root: Path, specs: list[str]
) -> dict[str, bytes]:
    """Fetch multiple `<commit>:<path>` blobs in a single `git cat-file --batch` call."""
    if not specs:
        return {}
    proc = subprocess.Popen(
        ["git", "-C", str(repo_root), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    payload = ("\n".join(specs) + "\n").encode("utf-8")
    proc.stdin.write(payload)
    proc.stdin.close()

    results: dict[str, bytes] = {}
    for spec in specs:
        header = proc.stdout.readline()
        if not header:
            break
        header_str = header.decode("utf-8", errors="replace").rstrip("\r\n")
        parts = header_str.split(" ")
        if len(parts) >= 2 and parts[1] == "missing":
            continue
        size = int(parts[-1])
        blob = proc.stdout.read(size)
        proc.stdout.read(1)  # trailing LF
        results[spec] = blob

    proc.wait()
    if proc.returncode != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"git cat-file --batch failed: {err}")
    return results


def _chunks_map(
    src_bytes: bytes,
    file_path: str,
    repo: str,
    parser: tree_sitter.Parser,
) -> dict[str, CodeChunk]:
    return {
        chunk.key: chunk
        for chunk in extract_python_chunks(
            src_bytes, file_path=file_path, repo=repo, parser=parser
        )
    }


def extract_git_commit_churn(
    repo_path: str | Path,
    max_commits: int = 500,
    min_changed_chunks: int = 1,
    repo_name: str | None = None,
) -> tuple[list[CodeChunk], list[CommitDelta]]:
    """Replay git history into an initial base snapshot and chronological CommitDeltas.

    Uses first-parent git history so each CommitDelta transitions cleanly from the
    preceding state, re-parsing changed `.py` files with Tree-sitter.
    """
    if max_commits < 0:
        raise ValueError(f"max_commits must be non-negative, got {max_commits}")
    if min_changed_chunks < 0:
        raise ValueError(
            f"min_changed_chunks must be non-negative, got {min_changed_chunks}"
        )

    root = Path(repo_path).resolve()
    repo = repo_name if repo_name is not None else root.name

    log_raw = _run_git(
        root,
        [
            "log",
            "--first-parent",
            f"-n{max_commits + 1}",
            "--reverse",
            "--format=%H%x00%s%x01",
        ],
    )
    commits: list[tuple[str, str]] = []
    for entry in log_raw.split(b"\x01"):
        cleaned = entry.strip(b"\r\n")
        if not cleaned:
            continue
        h_bytes, _, msg_bytes = cleaned.partition(b"\x00")
        commits.append(
            (
                h_bytes.decode("ascii"),
                msg_bytes.decode("utf-8", errors="replace"),
            )
        )

    if not commits:
        return [], []

    parser = _make_parser()
    base_hash = commits[0][0]
    tree_raw = _run_git(root, ["ls-tree", "-r", "-z", "--name-only", base_hash])
    base_py_paths = sorted(
        p.decode("utf-8", errors="replace")
        for p in tree_raw.split(b"\x00")
        if p and p.endswith(b".py")
    )

    base_specs = [f"{base_hash}:{p}" for p in base_py_paths]
    base_blobs = _batch_read_blobs(root, base_specs)
    file_chunks: dict[str, dict[str, CodeChunk]] = {}
    base_chunks: list[CodeChunk] = []
    for path in base_py_paths:
        blob = base_blobs.get(f"{base_hash}:{path}")
        if blob is None:
            continue
        cmap = _chunks_map(blob, path, repo, parser)
        file_chunks[path] = cmap
        base_chunks.extend(cmap.values())

    deltas: list[CommitDelta] = []
    pending_removed: set[str] = set()
    pending_added: dict[str, CodeChunk] = {}

    for idx in range(1, len(commits)):
        prev_hash = commits[idx - 1][0]
        cur_hash, cur_msg = commits[idx]
        diff_raw = _run_git(
            root,
            ["diff", "--name-status", "-z", "--no-renames", prev_hash, cur_hash],
        )
        tokens = [t for t in diff_raw.split(b"\x00") if t]
        changed_files: list[tuple[str, str]] = []
        fetch_specs: list[str] = []
        for i in range(0, len(tokens) - 1, 2):
            status = tokens[i].decode("ascii", errors="replace")
            path = tokens[i + 1].decode("utf-8", errors="replace")
            if not path.endswith(".py"):
                continue
            changed_files.append((status, path))
            if not status.startswith("D"):
                fetch_specs.append(f"{cur_hash}:{path}")

        blobs = _batch_read_blobs(root, fetch_specs) if fetch_specs else {}
        commit_removed: list[str] = []
        commit_added: list[CodeChunk] = []

        for status, path in changed_files:
            old_map = file_chunks.get(path, {})
            if status.startswith("D"):
                commit_removed.extend(old_map.keys())
                file_chunks.pop(path, None)
                continue

            blob = blobs.get(f"{cur_hash}:{path}", b"")
            new_map = _chunks_map(blob, path, repo, parser)
            for k in old_map:
                if k not in new_map:
                    commit_removed.append(k)
            for k, new_chunk in new_map.items():
                old_chunk = old_map.get(k)
                if old_chunk is None:
                    commit_added.append(new_chunk)
                elif old_chunk.text != new_chunk.text:
                    commit_removed.append(k)
                    commit_added.append(new_chunk)
            file_chunks[path] = new_map

        # Coalesce into pending buffer so skipped commits never leave dangling keys.
        for k in commit_removed:
            if k in pending_added:
                del pending_added[k]
            else:
                pending_removed.add(k)
        for chunk in commit_added:
            pending_added[chunk.key] = chunk

        unique_changed = len(pending_removed | set(pending_added.keys()))
        if unique_changed >= min_changed_chunks and (pending_removed or pending_added):
            deltas.append(
                CommitDelta(
                    commit_hash=cur_hash,
                    message=cur_msg,
                    removed_keys=sorted(pending_removed),
                    added_chunks=list(pending_added.values()),
                )
            )
            pending_removed.clear()
            pending_added.clear()

    return base_chunks, deltas


__all__ = [
    "CodeChunk",
    "CommitDelta",
    "extract_python_chunks",
    "extract_repo_chunks",
    "extract_git_commit_churn",
]
