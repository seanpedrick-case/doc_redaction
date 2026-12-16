"""Regression tests for secure_path_utils repo-root detection.

A stale ``build/lib`` copy of the package used to shadow the real ``tools``
package during eval benchmark runs, making ``_REDACTION_REPO_ROOT`` resolve to
``build/lib`` and causing "Path must be under the app repo, ..." errors in the
post-run policy gate (tools/verify_redaction_coverage.py).
"""

from __future__ import annotations

from pathlib import Path

from tools.secure_path_utils import _REDACTION_REPO_ROOT, _find_repo_root


def test_repo_root_is_real_repo():
    assert (Path(_REDACTION_REPO_ROOT) / "pyproject.toml").is_file()
    assert (Path(_REDACTION_REPO_ROOT) / "tools" / "config.py").is_file()


def test_find_repo_root_walks_up_from_build_lib(tmp_path):
    # Simulate a stale build artifact: tmp/build/lib/tools/secure_path_utils.py
    # with the real repo markers at tmp/
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "config.py").write_text("", encoding="utf-8")
    stale = tmp_path / "build" / "lib" / "tools"
    stale.mkdir(parents=True)
    stale_file = stale / "secure_path_utils.py"
    stale_file.write_text("", encoding="utf-8")

    assert _find_repo_root(stale_file) == tmp_path.resolve()


def test_find_repo_root_falls_back_to_parent_of_tools(tmp_path):
    # No repo markers anywhere: fall back to parent of tools/ (old behaviour)
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    mod = tools_dir / "secure_path_utils.py"
    mod.write_text("", encoding="utf-8")

    assert _find_repo_root(mod) == tmp_path.resolve()


def test_build_lib_shadowing_no_longer_breaks_path_validation(tmp_path):
    """End-to-end: with tools resolved from a build/lib-style copy, a real repo
    path must still validate (root detection walks up to the real repo)."""
    from tools.secure_path_utils import resolve_existing_io_path

    repo_root = Path(_REDACTION_REPO_ROOT).resolve()
    # A path under the real repo must resolve even though this test process may
    # have build/ present in the tree
    target = repo_root / "pyproject.toml"
    assert resolve_existing_io_path(str(target)) == str(target)


def test_ensure_agent_imports_purges_stale_tools_module(monkeypatch, tmp_path):
    """If a stale build/lib copy of ``tools`` was imported first, the benchmark's
    _ensure_agent_imports must drop it so the repo copy is used instead."""
    import sys
    import types

    repo_root = Path(_REDACTION_REPO_ROOT).resolve()
    eval_dir = repo_root / "app_evals"
    for p in (
        str(eval_dir),
        str(repo_root / "agent-redact"),
        str(repo_root / "agent-redact" / "shared"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import run_agent_regression as rar

    # Snapshot the real tools modules so they can be restored afterwards: purging
    # them from sys.modules and re-importing would otherwise create a second
    # module object and break patch("tools....") in later tests of this worker.
    original_tools_modules = {
        k: v for k, v in sys.modules.items() if k == "tools" or k.startswith("tools.")
    }

    stale = types.ModuleType("tools")
    stale.__file__ = str(tmp_path / "build" / "lib" / "tools" / "__init__.py")
    monkeypatch.setitem(sys.modules, "tools", stale)
    monkeypatch.setitem(
        sys.modules,
        "tools.secure_path_utils",
        types.ModuleType("tools.secure_path_utils"),
    )

    try:
        rar._ensure_agent_imports()

        assert (
            "tools" not in sys.modules or "tools.secure_path_utils" not in sys.modules
        )
        import tools  # noqa: E402  -- re-import must resolve to the repo copy
        import tools.secure_path_utils  # noqa: E402,F401

        assert Path(tools.__file__).resolve().is_relative_to(repo_root)
        assert (
            Path(sys.modules["tools.secure_path_utils"].__file__)
            .resolve()
            .is_relative_to(repo_root)
        )
    finally:
        # Restore the original module objects so later tests in this worker that
        # patch "tools.*" attributes keep working.
        for name in [m for m in sys.modules if m == "tools" or m.startswith("tools.")]:
            if name not in original_tools_modules:
                del sys.modules[name]
        sys.modules.update(original_tools_modules)
