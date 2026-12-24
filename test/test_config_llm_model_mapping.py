"""Local transformers LLM model-choice mapping tests (tools/config.py)."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_config_probe(env_overrides: dict) -> subprocess.CompletedProcess:
    """Import tools.config in a fresh subprocess with the given env vars set.

    A subprocess is used so the module-level mapping chain in tools/config.py
    re-runs with the probed model choice without polluting the pytest process.
    """
    lines = ["import os"]
    for key, value in env_overrides.items():
        lines.append(f"os.environ[{key!r}] = {value!r}")
    lines.append("import tools.config as c")
    lines.append(
        "print('PROBE:', c.LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE,"
        " c.LOCAL_TRANSFORMERS_LLM_PII_REPO_ID, c.MULTIMODAL_PROMPT_FORMAT,"
        " sep='|')"
    )
    return subprocess.run(
        [sys.executable, "-c", "\n".join(lines)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=180,
    )


def test_muse_glimmer_15_30b_model_choice_mapping():
    result = _run_config_probe(
        {
            "LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE": "Muse Glimmer 1.5 30B",
            "MUSE_GLIMMER_15_30B_REPO_TRANSFORMERS_ID": (
                "meta-models/Muse-Glimmer-1.5-30B"
            ),
        }
    )
    assert result.returncode == 0, result.stderr
    probe_lines = [
        line for line in result.stdout.splitlines() if line.startswith("PROBE:")
    ]
    assert len(probe_lines) == 1, result.stdout
    _, choice, repo_id, multimodal = probe_lines[0].split("|")
    assert choice.strip() == "Muse Glimmer 1.5 30B"
    assert repo_id.strip() == "meta-models/Muse-Glimmer-1.5-30B"
    assert multimodal.strip() == "True"
