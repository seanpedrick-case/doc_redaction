"""Local transformers LLM model-choice mapping tests (tools/config.py)."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Folder env vars that tools/config.py validates at import time, raising when a
# value points outside the app directory. Other tests in the suite leak such
# vars into os.environ (e.g. bootstrap tests pointing them at pytest tmp dirs),
# so the probe subprocess must not inherit them.
_FOLDER_ENV_VARS = frozenset(
    {
        "CONFIG_FOLDER",
        "OUTPUT_FOLDER",
        "INPUT_FOLDER",
        "GRADIO_TEMP_DIR",
        "MPLCONFIGDIR",
        "FEEDBACK_LOGS_FOLDER",
        "ACCESS_LOGS_FOLDER",
        "USAGE_LOGS_FOLDER",
        "TESSERACT_DATA_FOLDER",
        "POPPLER_FOLDER",
        "MODEL_CACHE_PATH",
        "PADDLE_MODEL_PATH",
        "PADDLE_FONT_PATH",
        "SPACY_MODEL_PATH",
        "SESSION_SECURITY_LOG_FOLDER",
        "DIRECT_MODE_OUTPUT_DIR",
    }
)


def _run_config_probe(env_overrides: dict) -> subprocess.CompletedProcess:
    """Import tools.config in a fresh subprocess with the given env vars set.

    A subprocess is used so the module-level mapping chain in tools/config.py
    re-runs with the probed model choice without polluting the pytest process.
    Validated folder env vars are scrubbed from the inherited environment so
    values leaked by other tests cannot make the tools.config import raise.
    """
    lines = ["import tools.config as c"]
    lines.append(
        "print('PROBE:', c.LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE,"
        " c.LOCAL_TRANSFORMERS_LLM_PII_REPO_ID, c.MULTIMODAL_PROMPT_FORMAT,"
        " sep='|')"
    )
    probe_env = {
        key: value
        for key, value in os.environ.items()
        if key not in _FOLDER_ENV_VARS
    }
    probe_env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", "\n".join(lines)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=180,
        env=probe_env,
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
