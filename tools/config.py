import logging
import os
import re
import socket
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import List

import bleach
from dotenv import load_dotenv

from tools.secure_path_utils import (
    secure_file_read,
    secure_path_join,
    validate_path_safety,
)

today_rev = datetime.now().strftime("%Y%m%d")
HOST_NAME = socket.gethostname()


def _get_env_list(env_var_name: str) -> List[str]:
    """Parses a comma-separated environment variable into a list of strings."""
    value = env_var_name[1:-1].strip().replace('"', "").replace("'", "")
    if not value:
        return []
    # Split by comma and filter out any empty strings that might result from extra commas
    return [s.strip() for s in value.split(",") if s.strip()]


# Set or retrieve configuration variables for the redaction app


def convert_string_to_boolean(value: str) -> bool:
    """Convert string to boolean, handling various formats."""
    if isinstance(value, bool):
        return value
    elif value in ["True", "1", "true", "TRUE"]:
        return True
    elif value in ["False", "0", "false", "FALSE"]:
        return False
    else:
        raise ValueError(f"Invalid boolean value: {value}")


def ensure_folder_within_app_directory(
    folder_path: str, app_base_dir: str = None
) -> str:
    """
    Ensure that a folder path is within the app directory for security.

    This function validates that user-defined folder paths are contained within
    the app directory to prevent path traversal attacks and ensure data isolation.

    Args:
        folder_path: The folder path to validate and normalize
        app_base_dir: The base directory of the app (defaults to current working directory)

    Returns:
        A normalized folder path that is guaranteed to be within the app directory

    Raises:
        ValueError: If the path cannot be safely contained within the app directory
    """
    if not folder_path or not folder_path.strip():
        return folder_path

    # Get the app base directory (where the app is run from)
    if app_base_dir is None:
        app_base_dir = os.getcwd()

    app_base_dir = Path(app_base_dir).resolve()
    folder_path = folder_path.strip()

    # Preserve trailing separator preference
    has_trailing_sep = folder_path.endswith(("/", "\\"))

    # Handle special case for "TEMP" - this is handled separately in the code
    # if folder_path == "TEMP":
    #     return folder_path

    # Handle absolute paths. Do not call Path.resolve() on untrusted input (CodeQL
    # py/path-injection); use normpath + abspath + commonpath like validate_path_safety.
    if os.path.isabs(folder_path):
        base_norm = os.path.normpath(os.path.abspath(str(app_base_dir)))
        candidate = os.path.normpath(os.path.abspath(folder_path))
        try:
            common = os.path.commonpath([candidate, base_norm])
        except ValueError:
            common = None
        if common == base_norm:
            result = candidate
            if has_trailing_sep and not result.endswith(os.sep):
                result = result + os.sep
            return result
        # Path is outside app directory - this is a security issue
        # For system paths like /usr/share/tessdata, we'll allow them but log a warning
        # For other absolute paths outside app directory, we'll raise an error
        normalized_path = candidate.lower()
        system_path_prefixes = [
            "/usr",
            "/opt",
            "/var",
            "/etc",
            "/tmp",
        ]
        if any(normalized_path.startswith(prefix) for prefix in system_path_prefixes):
            # System paths are allowed but we log a warning
            # print(f"Warning: Using system path outside app directory: {folder_path}")
            return folder_path
        else:
            raise ValueError(
                f"Folder path '{folder_path}' is outside the app directory '{app_base_dir}'. "
                f"For security, all user-defined folder paths must be within the app directory."
            )

    # Handle relative paths - ensure they're within app directory
    try:
        # Use secure_path_join to safely join and validate
        # This will prevent path traversal attacks (e.g., "../../etc/passwd")
        safe_path = secure_path_join(app_base_dir, folder_path)
        result = str(safe_path)
        if has_trailing_sep and not result.endswith(os.sep):
            result = result + os.sep
        return result
    except (PermissionError, ValueError) as e:
        # If path contains dangerous patterns, sanitize and try again
        # Extract just the folder name from the path to prevent traversal
        folder_name = os.path.basename(folder_path.rstrip("/\\"))
        if folder_name:
            safe_path = secure_path_join(app_base_dir, folder_name)
            result = str(safe_path)
            if has_trailing_sep and not result.endswith(os.sep):
                result = result + os.sep
            print(
                f"Warning: Sanitised folder path '{folder_path}' to '{result}' for security"
            )
            return result
        else:
            raise ValueError(
                f"Cannot safely normalize folder path: {folder_path}"
            ) from e


# Env vars owned by the external ``pi`` coding-agent CLI (not renamed to AGENT_*).
_EXTERNAL_PI_ENV_VARS = frozenset({"PI_OFFLINE", "PI_SKIP_VERSION_CHECK"})


def migrate_legacy_pi_env_vars() -> None:
    """
    Backward-compat: mirror legacy ``PI_*`` env vars onto the new ``AGENT_*`` names.

    Historic ``PI_*`` variables were renamed to ``AGENT_*``. When a deployment or
    config file still sets an old name, copy its value onto the new key if unset.
    A legacy ``PI_AGENT_*`` key collapses to ``AGENT_*``; vars owned by the external
    ``pi`` CLI are left untouched. Safe to call repeatedly.
    """
    for key in list(os.environ.keys()):
        if not key.startswith("PI_") or key in _EXTERNAL_PI_ENV_VARS:
            continue
        rest = key[3:]
        new_key = rest if rest.startswith("AGENT") else "AGENT_" + rest
        if new_key not in os.environ:
            os.environ[new_key] = os.environ[key]


def get_or_create_env_var(var_name: str, default_value: str, print_val: bool = False):
    """
    Get an environmental variable, and set it to a default value if it doesn't exist
    """
    # Get the environment variable if it exists
    value = os.environ.get(var_name)

    # If it doesn't exist, set the environment variable to the default value
    if value is None:
        os.environ[var_name] = default_value
        value = default_value

    if print_val is True:
        print(f"The value of {var_name} is {value}")

    return value


def add_folder_to_path(folder_path: str):
    """
    Check if a folder exists on your system. If so, get the absolute path and then add it to the system Path variable if it doesn't already exist. Function is only relevant for locally-created executable files based on this app (when using pyinstaller it creates a _internal folder that contains tesseract and poppler. These need to be added to the system path to enable the app to run)
    """

    if os.path.exists(folder_path) and os.path.isdir(folder_path):
        # print(folder_path, "folder exists.")

        # Resolve relative path to absolute path
        absolute_path = os.path.abspath(folder_path)

        current_path = os.environ["PATH"]
        if absolute_path not in current_path.split(os.pathsep):
            full_path_extension = absolute_path + os.pathsep + current_path
            os.environ["PATH"] = full_path_extension
            # print(f"Updated PATH with: ", full_path_extension)
        else:
            pass
            # print(f"Directory {folder_path} already exists in PATH.")
    else:
        print(f"Folder not found at {folder_path} - not added to PATH")


def validate_safe_url(
    url_candidate: str,
    allowed_domains: list = None,
    *,
    fallback: str = "https://seanpedrick-case.github.io/doc_redaction",
) -> str:
    """
    Validate and return a safe URL with enhanced security checks.
    """
    if allowed_domains is None:
        allowed_domains = [
            "seanpedrick-case.github.io",
            "github.io",
            "github.com",
            "sharepoint.com",
        ]

    try:
        parsed = urllib.parse.urlparse(url_candidate)

        # Basic structure validation
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("Invalid URL structure")

        # Security checks
        if parsed.scheme not in ["https"]:  # Only allow HTTPS
            raise ValueError("Only HTTPS URLs are allowed for security")

        # Domain validation
        domain = parsed.netloc.lower()
        if not any(domain.endswith(allowed) for allowed in allowed_domains):
            raise ValueError(f"Domain not in allowed list: {domain}")

        # Additional security checks
        if any(
            suspicious in domain for suspicious in ["..", "//", "javascript:", "data:"]
        ):
            raise ValueError("Suspicious URL patterns detected")

        # Path validation (prevent path traversal)
        if ".." in parsed.path or "//" in parsed.path:
            raise ValueError("Path traversal attempts detected")

        return url_candidate

    except Exception as e:
        print(f"URL validation failed: {e}")
        return fallback


def sanitize_markdown_text(text: str) -> str:
    """
    Sanitize markdown text by removing dangerous HTML/scripts while preserving
    safe markdown syntax.
    """
    if not text or not isinstance(text, str):
        return ""

    # Remove dangerous HTML tags and scripts using bleach
    # Define allowed tags for markdown (customize as needed)
    allowed_tags = [
        "a",
        "b",
        "strong",
        "em",
        "i",
        "u",
        "code",
        "pre",
        "blockquote",
        "ul",
        "ol",
        "li",
        "p",
        "br",
        "hr",
    ]
    allowed_attributes = {"a": ["href", "title", "rel"]}
    # Clean the text to strip (remove) any tags not in allowed_tags, and remove all script/iframe/etc.
    text = bleach.clean(
        text, tags=allowed_tags, attributes=allowed_attributes, strip=True
    )

    # Remove iframe, object, embed tags (should already be stripped, but keep for redundancy)
    text = re.sub(
        r"<(iframe|object|embed)[^>]*>.*?</\1>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Remove event handlers (onclick, onerror, etc.)
    text = re.sub(r'\s*on\w+\s*=\s*["\'][^"\']*["\']', "", text, flags=re.IGNORECASE)

    # Remove javascript: and data: URLs from markdown links
    text = re.sub(
        r"\[([^\]]+)\]\(javascript:[^\)]+\)", r"[\1]", text, flags=re.IGNORECASE
    )
    text = re.sub(r"\[([^\]]+)\]\(data:[^\)]+\)", r"[\1]", text, flags=re.IGNORECASE)

    # Remove dangerous HTML attributes
    text = re.sub(
        r'\s*(style|onerror|onload|onclick)\s*=\s*["\'][^"\']*["\']',
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text.strip()


###
# LOAD CONFIG FROM ENV FILE
###

CONFIG_FOLDER = get_or_create_env_var("CONFIG_FOLDER", "config/")
CONFIG_FOLDER = ensure_folder_within_app_directory(CONFIG_FOLDER)

APP_TYPE = get_or_create_env_var("APP_TYPE", "redaction-app")
# "agent" is the current agentic UI app type; "pi" is accepted for backward compatibility.
if APP_TYPE.strip().lower() in ("agent", "pi"):
    # Config file renamed agent.env (legacy: pi_agent.env). Prefer the new name,
    # fall back to the legacy file only when it exists but agent.env does not.
    APP_CONFIG_FILE = "agent.env"
    if not os.path.exists(CONFIG_FOLDER + APP_CONFIG_FILE) and os.path.exists(
        CONFIG_FOLDER + "pi_agent.env"
    ):
        APP_CONFIG_FILE = "pi_agent.env"
else:
    APP_CONFIG_FILE = "app_config.env"

# If you have an aws_config env file in the config folder, you can load in app variables this way, e.g. 'config/app_config.env'
APP_CONFIG_PATH = get_or_create_env_var(
    "APP_CONFIG_PATH", CONFIG_FOLDER + APP_CONFIG_FILE
)  # e.g. config/app_config.env


def _load_app_config_files(
    app_config_path: str, app_config_file: str, config_folder: str
) -> None:
    """
    Load the app config file into the process env.

    For agentic tasks (``agent.env`` / ``pi_agent.env``), the agent file has priority
    over ``app_config.env``: load the agent file first with ``override=False`` (the
    real process env still wins), then ``app_config.env`` as a fallback for keys the
    agent file does not define (e.g. ``CUSTOM_VLM_BACKEND``).
    """
    if not app_config_path or not os.path.exists(app_config_path):
        return
    print(f"Loading app variables from config file {app_config_path}")
    # Do not override task/compose env (e.g. ECS ``AGENT_DEFAULT_PROVIDER``).
    load_dotenv(app_config_path, override=False)
    if app_config_file in ("agent.env", "pi_agent.env"):
        app_config_fallback = config_folder + "app_config.env"
        if os.path.exists(app_config_fallback) and os.path.abspath(
            app_config_fallback
        ) != os.path.abspath(app_config_path):
            # Fallback only — agent.env (loaded above) and the real process env win.
            load_dotenv(app_config_fallback, override=False)


if APP_CONFIG_PATH:
    _load_app_config_files(APP_CONFIG_PATH, APP_CONFIG_FILE, CONFIG_FOLDER)

###
# AWS OPTIONS
###

# If you have an aws_config env file in the config folder, you can load in AWS keys this way, e.g. 'env/aws_config.env'
AWS_CONFIG_PATH = get_or_create_env_var(
    "AWS_CONFIG_PATH", ""
)  # e.g. config/aws_config.env

if AWS_CONFIG_PATH:
    if os.path.exists(AWS_CONFIG_PATH):
        print(f"Loading AWS variables from config file {AWS_CONFIG_PATH}")
        load_dotenv(AWS_CONFIG_PATH)

# Honour legacy PI_* env/config names by mirroring them onto the new AGENT_* keys.
migrate_legacy_pi_env_vars()

RUN_AWS_FUNCTIONS = convert_string_to_boolean(
    get_or_create_env_var("RUN_AWS_FUNCTIONS", "False")
)

AWS_REGION = get_or_create_env_var("AWS_REGION", "")

AWS_CLIENT_ID = get_or_create_env_var("AWS_CLIENT_ID", "")

AWS_CLIENT_SECRET = get_or_create_env_var("AWS_CLIENT_SECRET", "")

AWS_USER_POOL_ID = get_or_create_env_var("AWS_USER_POOL_ID", "")

AWS_ACCESS_KEY = get_or_create_env_var("AWS_ACCESS_KEY", "")
# if AWS_ACCESS_KEY: print(f'AWS_ACCESS_KEY found in environment variables')

AWS_SECRET_KEY = get_or_create_env_var("AWS_SECRET_KEY", "")
# if AWS_SECRET_KEY: print(f'AWS_SECRET_KEY found in environment variables')

DOCUMENT_REDACTION_BUCKET = get_or_create_env_var("DOCUMENT_REDACTION_BUCKET", "")

# GuardDuty Malware Protection for S3 — stage uploads for scan before processing
SCAN_UPLOADS_FOR_MALWARE = convert_string_to_boolean(
    get_or_create_env_var("SCAN_UPLOADS_FOR_MALWARE", "False")
)
MALWARE_SCAN_S3_BUCKET = get_or_create_env_var("MALWARE_SCAN_S3_BUCKET", "")
MALWARE_SCAN_S3_PREFIX = get_or_create_env_var(
    "MALWARE_SCAN_S3_PREFIX", "upload-staging/"
)
MALWARE_SCAN_POLL_INTERVAL_SEC = float(
    get_or_create_env_var("MALWARE_SCAN_POLL_INTERVAL_SEC", "2.0")
)
MALWARE_SCAN_TIMEOUT_SEC = float(
    get_or_create_env_var("MALWARE_SCAN_TIMEOUT_SEC", "300.0")
)
MALWARE_SCAN_SHOW_CHECKING_INFO = convert_string_to_boolean(
    get_or_create_env_var("MALWARE_SCAN_SHOW_CHECKING_INFO", "True")
)


def malware_scan_enabled() -> bool:
    """True when upload malware scanning should run (AWS + bucket + feature flag)."""
    return (
        SCAN_UPLOADS_FOR_MALWARE
        and RUN_AWS_FUNCTIONS
        and bool((MALWARE_SCAN_S3_BUCKET or "").strip())
    )


# Should the app prioritise using AWS SSO over using API keys stored in environment variables/secrets (defaults to yes)
PRIORITISE_SSO_OVER_AWS_ENV_ACCESS_KEYS = convert_string_to_boolean(
    get_or_create_env_var("PRIORITISE_SSO_OVER_AWS_ENV_ACCESS_KEYS", "True")
)

# Custom headers e.g. if routing traffic through Cloudfront
# Retrieving or setting CUSTOM_HEADER
CUSTOM_HEADER = get_or_create_env_var("CUSTOM_HEADER", "")

# Retrieving or setting CUSTOM_HEADER_VALUE
CUSTOM_HEADER_VALUE = get_or_create_env_var("CUSTOM_HEADER_VALUE", "")

###
# Image options
###
IMAGES_DPI = float(get_or_create_env_var("IMAGES_DPI", "300.0"))
LOAD_TRUNCATED_IMAGES = convert_string_to_boolean(
    get_or_create_env_var("LOAD_TRUNCATED_IMAGES", "True")
)
MAX_IMAGE_PIXELS = get_or_create_env_var(
    "MAX_IMAGE_PIXELS", ""
)  # Changed to None if blank in file_conversion.py

# Whether to merge nearby bounding boxes (reconstruction + grouping + horizontal merge)
MERGE_BOUNDING_BOXES = convert_string_to_boolean(
    get_or_create_env_var("MERGE_BOUNDING_BOXES", "True")
)

MAX_SPACES_GPU_RUN_TIME = int(
    get_or_create_env_var("MAX_SPACES_GPU_RUN_TIME", "60")
)  # Maximum number of seconds to run the GPU on Spaces

###
# File I/O options
###

SESSION_OUTPUT_FOLDER = convert_string_to_boolean(
    get_or_create_env_var("SESSION_OUTPUT_FOLDER", "False")
)  # i.e. do you want your input and output folders saved within a subfolder based on session hash value within output/input folders

OUTPUT_FOLDER = get_or_create_env_var("GRADIO_OUTPUT_FOLDER", "output/")  # 'output/'
INPUT_FOLDER = get_or_create_env_var("GRADIO_INPUT_FOLDER", "input/")  # 'input/'

# Whether to automatically upload redaction outputs to S3
SAVE_OUTPUTS_TO_S3 = convert_string_to_boolean(
    get_or_create_env_var("SAVE_OUTPUTS_TO_S3", "False")
)

# Base S3 folder (key prefix) for saving redaction outputs within the DOCUMENT_REDACTION_BUCKET.
# If left blank, S3 uploads for outputs will be skipped even if SAVE_OUTPUTS_TO_S3 is True.
S3_OUTPUTS_FOLDER = get_or_create_env_var("S3_OUTPUTS_FOLDER", "output/")

S3_OUTPUTS_BUCKET = get_or_create_env_var(
    "S3_OUTPUTS_BUCKET", DOCUMENT_REDACTION_BUCKET
)


OUTPUT_FOLDER = ensure_folder_within_app_directory(OUTPUT_FOLDER)
INPUT_FOLDER = ensure_folder_within_app_directory(INPUT_FOLDER)

GRADIO_TEMP_DIR = get_or_create_env_var(
    "GRADIO_TEMP_DIR", ""
)  # Default Gradio temp folder
if GRADIO_TEMP_DIR:
    GRADIO_TEMP_DIR = ensure_folder_within_app_directory(GRADIO_TEMP_DIR)
MPLCONFIGDIR = get_or_create_env_var("MPLCONFIGDIR", "")  # Matplotlib cache folder
if MPLCONFIGDIR:
    MPLCONFIGDIR = ensure_folder_within_app_directory(MPLCONFIGDIR)

###
# LOGGING OPTIONS
###

# By default, logs are put into a subfolder of today's date and the host name of the instance running the app. This is to avoid at all possible the possibility of log files from one instance overwriting the logs of another instance on S3. If running the app on one system always, or just locally, it is not necessary to make the log folders so specific.
# Another way to address this issue would be to write logs to another type of storage, e.g. database such as dynamodb. I may look into this in future.

SAVE_LOGS_TO_CSV = convert_string_to_boolean(
    get_or_create_env_var("SAVE_LOGS_TO_CSV", "True")
)

USE_LOG_SUBFOLDERS = convert_string_to_boolean(
    get_or_create_env_var("USE_LOG_SUBFOLDERS", "True")
)

FEEDBACK_LOGS_FOLDER = get_or_create_env_var("FEEDBACK_LOGS_FOLDER", "feedback/")
ACCESS_LOGS_FOLDER = get_or_create_env_var("ACCESS_LOGS_FOLDER", "logs/")
USAGE_LOGS_FOLDER = get_or_create_env_var("USAGE_LOGS_FOLDER", "usage/")

# Ensure log folders are within app directory before adding subfolders
FEEDBACK_LOGS_FOLDER = ensure_folder_within_app_directory(FEEDBACK_LOGS_FOLDER)
ACCESS_LOGS_FOLDER = ensure_folder_within_app_directory(ACCESS_LOGS_FOLDER)
USAGE_LOGS_FOLDER = ensure_folder_within_app_directory(USAGE_LOGS_FOLDER)

if USE_LOG_SUBFOLDERS:
    day_log_subfolder = today_rev + "/"
    host_name_subfolder = HOST_NAME + "/"
    full_log_subfolder = day_log_subfolder + host_name_subfolder

    FEEDBACK_LOGS_FOLDER = FEEDBACK_LOGS_FOLDER + full_log_subfolder
    ACCESS_LOGS_FOLDER = ACCESS_LOGS_FOLDER + full_log_subfolder
    USAGE_LOGS_FOLDER = USAGE_LOGS_FOLDER + full_log_subfolder

    # Re-validate after adding subfolders to ensure still within app directory
    FEEDBACK_LOGS_FOLDER = ensure_folder_within_app_directory(FEEDBACK_LOGS_FOLDER)
    ACCESS_LOGS_FOLDER = ensure_folder_within_app_directory(ACCESS_LOGS_FOLDER)
    USAGE_LOGS_FOLDER = ensure_folder_within_app_directory(USAGE_LOGS_FOLDER)

S3_FEEDBACK_LOGS_FOLDER = get_or_create_env_var(
    "S3_FEEDBACK_LOGS_FOLDER", "feedback/" + full_log_subfolder
)
S3_ACCESS_LOGS_FOLDER = get_or_create_env_var(
    "S3_ACCESS_LOGS_FOLDER", "logs/" + full_log_subfolder
)
S3_USAGE_LOGS_FOLDER = get_or_create_env_var(
    "S3_USAGE_LOGS_FOLDER", "usage/" + full_log_subfolder
)

# Should the redacted file name be included in the logs? In some instances, the names of the files themselves could be sensitive, and should not be disclosed beyond the app. So, by default this is false.
DISPLAY_FILE_NAMES_IN_LOGS = convert_string_to_boolean(
    get_or_create_env_var("DISPLAY_FILE_NAMES_IN_LOGS", "False")
)

# Unified access + session-activity log schema (page opens and security events share one
# CSV / DynamoDB table). Override via CSV_ACCESS_LOG_HEADERS / DYNAMODB_ACCESS_LOG_HEADERS
# only if you need a custom column set; blank means use this default.
ACCESS_LOG_UNIFIED_HEADERS = [
    "session_hash",
    "username",
    "host_name",
    "event",
    "ip_address",
    "user_agent",
    "status",
    "details",
]
_ACCESS_LOG_UNIFIED_HEADERS_ENV = (
    '["session_hash", "username", "host_name", "event", '
    '"ip_address", "user_agent", "status", "details"]'
)

# Further customisation options for CSV logs
CSV_ACCESS_LOG_HEADERS = get_or_create_env_var(
    "CSV_ACCESS_LOG_HEADERS", _ACCESS_LOG_UNIFIED_HEADERS_ENV
)  # If blank after parse, falls back to ACCESS_LOG_UNIFIED_HEADERS
CSV_FEEDBACK_LOG_HEADERS = get_or_create_env_var(
    "CSV_FEEDBACK_LOG_HEADERS", ""
)  # If blank, uses component labels
CSV_USAGE_LOG_HEADERS = get_or_create_env_var(
    "CSV_USAGE_LOG_HEADERS",
    '["session_hash_textbox", "doc_full_file_name_textbox", "data_full_file_name_textbox", "actual_time_taken_number",	"total_page_count",	"textract_query_number", "pii_detection_method", "comprehend_query_number",  "cost_code", "textract_handwriting_signature", "host_name_textbox", "text_extraction_method", "is_this_a_textract_api_call", "task", "vlm_model_name", "vlm_total_input_tokens", "vlm_total_output_tokens", "llm_model_name", "llm_total_input_tokens", "llm_total_output_tokens"]',
)  # If blank, uses component labels

### DYNAMODB logs. Whether to save to DynamoDB, and the headers of the table
SAVE_LOGS_TO_DYNAMODB = convert_string_to_boolean(
    get_or_create_env_var("SAVE_LOGS_TO_DYNAMODB", "False")
)

ACCESS_LOG_DYNAMODB_TABLE_NAME = get_or_create_env_var(
    "ACCESS_LOG_DYNAMODB_TABLE_NAME", "redaction_access_log"
)
DYNAMODB_ACCESS_LOG_HEADERS = get_or_create_env_var(
    "DYNAMODB_ACCESS_LOG_HEADERS", _ACCESS_LOG_UNIFIED_HEADERS_ENV
)

FEEDBACK_LOG_DYNAMODB_TABLE_NAME = get_or_create_env_var(
    "FEEDBACK_LOG_DYNAMODB_TABLE_NAME", "redaction_feedback"
)
DYNAMODB_FEEDBACK_LOG_HEADERS = get_or_create_env_var(
    "DYNAMODB_FEEDBACK_LOG_HEADERS", ""
)

USAGE_LOG_DYNAMODB_TABLE_NAME = get_or_create_env_var(
    "USAGE_LOG_DYNAMODB_TABLE_NAME", "redaction_usage"
)
DYNAMODB_USAGE_LOG_HEADERS = get_or_create_env_var("DYNAMODB_USAGE_LOG_HEADERS", "")

AGENT_USAGE_LOG_DYNAMODB_TABLE_NAME = get_or_create_env_var(
    "AGENT_USAGE_LOG_DYNAMODB_TABLE_NAME", "redaction_usage"
)

# Report logging to console?
LOGGING = convert_string_to_boolean(get_or_create_env_var("LOGGING", "False"))

if LOGGING:
    # Configure logging
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

LOG_FILE_NAME = get_or_create_env_var("LOG_FILE_NAME", "log.csv")
USAGE_LOG_FILE_NAME = get_or_create_env_var("USAGE_LOG_FILE_NAME", LOG_FILE_NAME)
FEEDBACK_LOG_FILE_NAME = get_or_create_env_var("FEEDBACK_LOG_FILE_NAME", LOG_FILE_NAME)
AGENT_USAGE_LOG_FILE_NAME = get_or_create_env_var(
    "AGENT_USAGE_LOG_FILE_NAME", "pi_usage_log.csv"
)
AGENT_LOG_CHAT_USAGE = convert_string_to_boolean(
    get_or_create_env_var("AGENT_LOG_CHAT_USAGE", "False")
)
CSV_PI_USAGE_LOG_HEADERS = get_or_create_env_var(
    "CSV_PI_USAGE_LOG_HEADERS",
    '["session_hash", "event", "document_name", "duration_seconds", "provider", "model", "host_name", "deployment_profile"]',
)
DYNAMODB_PI_USAGE_LOG_HEADERS = get_or_create_env_var(
    "DYNAMODB_PI_USAGE_LOG_HEADERS", ""
)


###
# Gradio general app options
###

FAVICON_PATH = get_or_create_env_var("FAVICON_PATH", "favicon.png")

RUN_FASTAPI = convert_string_to_boolean(get_or_create_env_var("RUN_FASTAPI", "False"))

RUN_MCP_SERVER = convert_string_to_boolean(
    get_or_create_env_var("RUN_MCP_SERVER", "False")
)

MAX_QUEUE_SIZE = int(get_or_create_env_var("MAX_QUEUE_SIZE", "20"))

MAX_FILE_SIZE = get_or_create_env_var("MAX_FILE_SIZE", "250mb").lower()

GRADIO_SERVER_NAME = get_or_create_env_var(
    "GRADIO_SERVER_NAME", "127.0.0.1"
)  # Use "0.0.0.0" for external access

GRADIO_SERVER_PORT = int(get_or_create_env_var("GRADIO_SERVER_PORT", "7860"))

ALLOWED_ORIGINS = get_or_create_env_var(
    "ALLOWED_ORIGINS", ""
)  # should be a list of allowed origins e.g. ['https://example.com', 'https://www.example.com']

ALLOWED_HOSTS = get_or_create_env_var("ALLOWED_HOSTS", "")

ROOT_PATH = get_or_create_env_var("ROOT_PATH", "")
FASTAPI_ROOT_PATH = get_or_create_env_var("FASTAPI_ROOT_PATH", "/")

DEFAULT_CONCURRENCY_LIMIT = int(get_or_create_env_var("DEFAULT_CONCURRENCY_LIMIT", "3"))

# Number of pages to loop through before breaking the function and restarting from the last finished page (not currently activated).
PAGE_BREAK_VALUE = int(get_or_create_env_var("PAGE_BREAK_VALUE", "99999"))

MAX_TIME_VALUE = int(get_or_create_env_var("MAX_TIME_VALUE", "999999"))
MAX_SIMULTANEOUS_FILES = int(get_or_create_env_var("MAX_SIMULTANEOUS_FILES", "10"))
MAX_DOC_PAGES = int(get_or_create_env_var("MAX_DOC_PAGES", "3000"))
MAX_TABLE_ROWS = int(get_or_create_env_var("MAX_TABLE_ROWS", "250000"))
MAX_TABLE_COLUMNS = int(get_or_create_env_var("MAX_TABLE_COLUMNS", "100"))
MAX_OPEN_TEXT_CHARACTERS = int(
    get_or_create_env_var("MAX_OPEN_TEXT_CHARACTERS", "50000")
)

# When loading for review, should PDFs have existing redaction annotations loaded in?
LOAD_REDACTION_ANNOTATIONS_FROM_PDF = convert_string_to_boolean(
    get_or_create_env_var("LOAD_REDACTION_ANNOTATIONS_FROM_PDF", "True")
)


# Create Tesseract and Poppler folders if you have installed them locally
TESSERACT_FOLDER = get_or_create_env_var(
    "TESSERACT_FOLDER", ""
)  #  # If installing for Windows, install Tesseract 5.5.0 from here: https://github.com/UB-Mannheim/tesseract/wiki. Then this environment variable should point to the Tesseract folder e.g. tesseract/
if TESSERACT_FOLDER:  # and not os.path.isabs(TESSERACT_FOLDER):
    # TESSERACT_FOLDER = ensure_folder_within_app_directory(TESSERACT_FOLDER)
    add_folder_to_path(TESSERACT_FOLDER)

TESSERACT_DATA_FOLDER = get_or_create_env_var(
    "TESSERACT_DATA_FOLDER", "/usr/share/tessdata"
)
# Only validate if it's a relative path (system paths like /usr/share/tessdata are allowed)
if TESSERACT_DATA_FOLDER and not os.path.isabs(TESSERACT_DATA_FOLDER):
    TESSERACT_DATA_FOLDER = ensure_folder_within_app_directory(TESSERACT_DATA_FOLDER)

POPPLER_FOLDER = get_or_create_env_var(
    "POPPLER_FOLDER", ""
)  # If installing on Windows,install Poppler from here https://github.com/oschwartz10612/poppler-windows. This variable needs to point to the poppler bin folder e.g. poppler/poppler-24.02.0/Library/bin/
if POPPLER_FOLDER and not os.path.isabs(POPPLER_FOLDER):
    POPPLER_FOLDER = ensure_folder_within_app_directory(POPPLER_FOLDER)
    add_folder_to_path(POPPLER_FOLDER)

SHOW_QUICKSTART = convert_string_to_boolean(
    get_or_create_env_var("SHOW_QUICKSTART", "False")
)

SHOW_SUMMARISATION = convert_string_to_boolean(
    get_or_create_env_var("SHOW_SUMMARISATION", "True")
)

SHOW_DUPLICATE_PAGES = convert_string_to_boolean(
    get_or_create_env_var("SHOW_DUPLICATE_PAGES", "True")
)

SHOW_WORD_EXCEL_REDACTION = convert_string_to_boolean(
    get_or_create_env_var("SHOW_WORD_EXCEL_REDACTION", "True")
)

REDACTION_SETTINGS_ACCORDION_OPEN = convert_string_to_boolean(
    get_or_create_env_var("REDACTION_SETTINGS_ACCORDION_OPEN", "False")
)

# Extraction and PII options open by default:
EXTRACTION_AND_PII_OPTIONS_OPEN_BY_DEFAULT = convert_string_to_boolean(
    get_or_create_env_var("EXTRACTION_AND_PII_OPTIONS_OPEN_BY_DEFAULT", "True")
)

### VLM model options and display

# List of models to use for text extraction
SELECTABLE_TEXT_EXTRACT_OPTION = get_or_create_env_var(
    "SELECTABLE_TEXT_EXTRACT_OPTION", "Local model - selectable text"
)
LOCAL_OCR_MODEL_TEXT_EXTRACT_OPTION = get_or_create_env_var(
    "LOCAL_OCR_MODEL_TEXT_EXTRACT_OPTION",
    "Local OCR model - PDFs without selectable text",
)
TEXTRACT_TEXT_EXTRACT_OPTION = get_or_create_env_var(
    "TEXTRACT_TEXT_EXTRACT_OPTION", "AWS Textract service - all PDF types"
)
BEDROCK_VLM_TEXT_EXTRACT_OPTION = get_or_create_env_var(
    "BEDROCK_VLM_TEXT_EXTRACT_OPTION", "AWS Bedrock VLM OCR - all PDF types"
)
GEMINI_VLM_TEXT_EXTRACT_OPTION = get_or_create_env_var(
    "GEMINI_VLM_TEXT_EXTRACT_OPTION", "Google Gemini VLM OCR - all PDF types"
)
AZURE_OPENAI_VLM_TEXT_EXTRACT_OPTION = get_or_create_env_var(
    "AZURE_OPENAI_VLM_TEXT_EXTRACT_OPTION", "Azure/OpenAI VLM OCR - all PDF types"
)

# When True, use a two-step OCR process for PDFs: try selectable text extraction per page first;
# only run OCR (Tesseract/Textract/VLM) on pages where no text could be extracted. Saves cost/time.
EFFICIENT_OCR = convert_string_to_boolean(
    get_or_create_env_var("EFFICIENT_OCR", "True")
)
# Minimum number of extractable words on a page to use text-only route; below this use OCR.
EFFICIENT_OCR_MIN_WORDS = int(get_or_create_env_var("EFFICIENT_OCR_MIN_WORDS", "20"))
# Minimum fraction of page area (MediaBox) that a single placement of an embedded image must
# cover to route the page through OCR in addition to the word-count rule. Reduces false
# positives from tiny icons/watermarks. Set to 0 to disable image-based routing (word count only).
EFFICIENT_OCR_MIN_IMAGE_COVERAGE_FRACTION = float(
    get_or_create_env_var("EFFICIENT_OCR_MIN_IMAGE_COVERAGE_FRACTION", "0.005")
)
# Minimum width and height (PDF points; ~pixels at 72 dpi) for an embedded image placement
# to count toward image-based OCR routing. Ignores tiny artifacts that still meet the area
# fraction on very small pages. Set to 0 to disable (area fraction only).
EFFICIENT_OCR_MIN_EMBEDDED_IMAGE_PX = max(
    0,
    int(get_or_create_env_var("EFFICIENT_OCR_MIN_EMBEDDED_IMAGE_PX", "10")),
)
# When True, pages processed via simple text extraction (SELECTABLE_TEXT_EXTRACT_OPTION,
# no OCR) are scanned for embedded images. Pages with images meeting the thresholds below
# are listed in a *_pages_with_images.csv output (and flagged in the run message) so text
# inside images, which text extraction does not read, can be reviewed by a human or agent.
# Only applies when simple text extraction is the OCR method; OCR-method runs (including
# EFFICIENT_OCR) never produce this list.
TEXT_EXTRACTION_IMAGE_REVIEW_ENABLED = convert_string_to_boolean(
    get_or_create_env_var("TEXT_EXTRACTION_IMAGE_REVIEW_ENABLED", "True")
)
# Minimum fraction of page area (MediaBox) that a single embedded image placement must cover
# to be listed. Defaults to the EFFICIENT_OCR image-routing threshold, so listed pages are
# ones EFFICIENT_OCR would have routed to OCR. Set to 0 to disable the scan.
TEXT_EXTRACTION_IMAGE_MIN_COVERAGE_FRACTION = float(
    get_or_create_env_var(
        "TEXT_EXTRACTION_IMAGE_MIN_COVERAGE_FRACTION",
        str(EFFICIENT_OCR_MIN_IMAGE_COVERAGE_FRACTION),
    )
)
# Minimum width and height (PDF points; ~pixels at 72 dpi) for an embedded image placement
# to be listed. Set to 0 to disable (area fraction only).
TEXT_EXTRACTION_IMAGE_MIN_EMBEDDED_IMAGE_PX = max(
    0,
    int(
        get_or_create_env_var(
            "TEXT_EXTRACTION_IMAGE_MIN_EMBEDDED_IMAGE_PX",
            str(EFFICIENT_OCR_MIN_EMBEDDED_IMAGE_PX),
        )
    ),
)
# Default max workers for parallel processing app-wide. Overridable by specific env vars below.
MAX_WORKERS = max(
    1,
    int(get_or_create_env_var("MAX_WORKERS", "8")),
)
# Dedicated worker cap for line->word segmentation. This path is CPU/memory heavy
# and can slow down when matching MAX_WORKERS on busy documents.
LINE_TO_WORD_SEGMENT_MAX_WORKERS = max(
    1,
    int(
        get_or_create_env_var(
            "LINE_TO_WORD_SEGMENT_MAX_WORKERS",
            str(min(MAX_WORKERS, 4)),
        )
    ),
)
# Max threads for OCR first pass in redact_image_pdf (1 = sequential). Enables parallel Textract/Tesseract/VLM.
OCR_FIRST_PASS_MAX_WORKERS = max(
    1,
    int(get_or_create_env_var("OCR_FIRST_PASS_MAX_WORKERS", str(MAX_WORKERS))),
)

# Maximum parallel workers for local Tesseract OCR. Keep this lower than MAX_WORKERS
# to avoid saturating CPU/RAM when running many pages concurrently.
TESSERACT_MAX_WORKERS = max(
    1,
    int(get_or_create_env_var("TESSERACT_MAX_WORKERS", "4")),
)

# Maximum parallel workers for local PaddleOCR page OCR. Often GPU-bound; keep low to
# avoid saturating VRAM or contending on a single PaddleOCR model instance.
PADDLE_MAX_WORKERS = int(get_or_create_env_var("PADDLE_MAX_WORKERS", "2"))

# Max threads for page-group summarisation in summarise_document (1 = sequential). Use 1 for local models.
SUMMARY_PAGE_GROUP_MAX_WORKERS = max(
    1,
    int(get_or_create_env_var("SUMMARY_PAGE_GROUP_MAX_WORKERS", str(MAX_WORKERS))),
)

# Concurrent tabular LLM PII cell queries for AWS Bedrock (rate-limit friendly cap).
LLM_PII_MAX_CONCURRENT_REQUESTS = max(
    1,
    int(
        get_or_create_env_var(
            "LLM_PII_MAX_CONCURRENT_REQUESTS", str(min(MAX_WORKERS, 10))
        )
    ),
)
# Local transformers and inference-server tabular PII: 1 = one generate()/HTTP call at a time
# (avoids CUDA contention on a single GPU and saturating one vLLM/llama.cpp replica).
LLM_PII_LOCAL_MAX_CONCURRENT_REQUESTS = max(
    1,
    int(get_or_create_env_var("LLM_PII_LOCAL_MAX_CONCURRENT_REQUESTS", "1")),
)

SHOW_LOCAL_TEXT_EXTRACTION_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_LOCAL_TEXT_EXTRACTION_OPTIONS", "True")
)
SHOW_AWS_TEXT_EXTRACTION_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AWS_TEXT_EXTRACTION_OPTIONS", "True")
)
SHOW_HYBRID_TEXTRACT_BEDROCK_CHECKBOX = convert_string_to_boolean(
    get_or_create_env_var("SHOW_HYBRID_TEXTRACT_BEDROCK_CHECKBOX", "False")
)
SHOW_BEDROCK_VLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_BEDROCK_VLM_MODELS", "False")
)
SHOW_GEMINI_VLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_GEMINI_VLM_MODELS", "False")
)
SHOW_AZURE_OPENAI_VLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AZURE_OPENAI_VLM_MODELS", "False")
)

# Show at least local options if everything mistakenly removed
if (
    not SHOW_LOCAL_TEXT_EXTRACTION_OPTIONS
    and not SHOW_AWS_TEXT_EXTRACTION_OPTIONS
    and not SHOW_BEDROCK_VLM_MODELS
    and not SHOW_GEMINI_VLM_MODELS
    and not SHOW_AZURE_OPENAI_VLM_MODELS
):
    SHOW_LOCAL_TEXT_EXTRACTION_OPTIONS = True

local_text_extraction_model_options = list()
aws_text_extraction_model_options = list()
cloud_vlm_model_options = list()

if SHOW_LOCAL_TEXT_EXTRACTION_OPTIONS:
    local_text_extraction_model_options.append(SELECTABLE_TEXT_EXTRACT_OPTION)
    local_text_extraction_model_options.append(LOCAL_OCR_MODEL_TEXT_EXTRACT_OPTION)

if SHOW_AWS_TEXT_EXTRACTION_OPTIONS:
    aws_text_extraction_model_options.append(TEXTRACT_TEXT_EXTRACT_OPTION)

if SHOW_BEDROCK_VLM_MODELS:
    cloud_vlm_model_options.append(BEDROCK_VLM_TEXT_EXTRACT_OPTION)

if SHOW_GEMINI_VLM_MODELS:
    cloud_vlm_model_options.append(GEMINI_VLM_TEXT_EXTRACT_OPTION)

if SHOW_AZURE_OPENAI_VLM_MODELS:
    cloud_vlm_model_options.append(AZURE_OPENAI_VLM_TEXT_EXTRACT_OPTION)

TEXT_EXTRACTION_MODELS = (
    local_text_extraction_model_options
    + aws_text_extraction_model_options
    + cloud_vlm_model_options
)
DO_INITIAL_TABULAR_DATA_CLEAN = convert_string_to_boolean(
    get_or_create_env_var("DO_INITIAL_TABULAR_DATA_CLEAN", "True")
)

### PII model options and display

# PII detection models
NO_REDACTION_PII_OPTION = get_or_create_env_var(
    "NO_REDACTION_PII_OPTION", "Only extract text (no redaction)"
)
LOCAL_PII_OPTION = get_or_create_env_var("LOCAL_PII_OPTION", "Local")
AWS_PII_OPTION = get_or_create_env_var("AWS_PII_OPTION", "AWS Comprehend")
AWS_LLM_PII_OPTION = get_or_create_env_var("AWS_LLM_PII_OPTION", "LLM (AWS Bedrock)")
INFERENCE_SERVER_PII_OPTION = get_or_create_env_var(
    "INFERENCE_SERVER_PII_OPTION", "Local inference server"
)
LOCAL_TRANSFORMERS_LLM_PII_OPTION = get_or_create_env_var(
    "LOCAL_TRANSFORMERS_LLM_PII_OPTION", "Local transformers LLM"
)
GLINER_PII_OPTION = get_or_create_env_var("GLINER_PII_OPTION", "GLiNER (local)")

SHOW_LOCAL_PII_DETECTION_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_LOCAL_PII_DETECTION_OPTIONS", "True")
)
SHOW_GLINER_PII_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_GLINER_PII_OPTIONS", "False")
)
SHOW_AWS_PII_DETECTION_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AWS_PII_DETECTION_OPTIONS", "True")
)
SHOW_INFERENCE_SERVER_PII_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_INFERENCE_SERVER_PII_OPTIONS", "False")
)
SHOW_TRANSFORMERS_LLM_PII_DETECTION_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_TRANSFORMERS_LLM_PII_DETECTION_OPTIONS", "False")
)
SHOW_AWS_BEDROCK_LLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AWS_BEDROCK_LLM_MODELS", "False")
)

# GLiNER zero-shot NER engine (requires the optional "gliner" package extra)
GLINER_MODEL_NAME = get_or_create_env_var(
    "GLINER_MODEL_NAME", "nvidia/gliner-PII"  # "urchade/gliner_multi-v2.1"
)
GLINER_DEVICE = get_or_create_env_var("GLINER_DEVICE", "cpu")
GLINER_SCORE_THRESHOLD = float(get_or_create_env_var("GLINER_SCORE_THRESHOLD", "0.3"))
GLINER_BATCH_SIZE = int(get_or_create_env_var("GLINER_BATCH_SIZE", "8"))
# Page text is chunked before inference; GLiNER v2 models cap around 384 tokens per call
GLINER_MAX_WORDS_PER_CHUNK = int(
    get_or_create_env_var("GLINER_MAX_WORDS_PER_CHUNK", "250")
)
# Entities that are deterministic regex/rule-based in the Local (spaCy/Presidio) engine.
# When the GLiNER method is selected, these are still run through the spaCy recognizers
# rather than the NER model, because they are pattern rules, not learned NER tags.
# CUSTOM/CUSTOM_FUZZY are word-list / fuzzy-match recognizers, so they are included.
GLINER_DETERMINISTIC_ENTITIES = get_or_create_env_var(
    "GLINER_DETERMINISTIC_ENTITIES",
    "['TITLES', 'STREETNAME', 'UKPOSTCODE', 'CUSTOM', 'CUSTOM_FUZZY']",
)


if (
    not SHOW_LOCAL_PII_DETECTION_OPTIONS
    and not SHOW_AWS_PII_DETECTION_OPTIONS
    and not SHOW_AWS_BEDROCK_LLM_MODELS
    and not SHOW_TRANSFORMERS_LLM_PII_DETECTION_OPTIONS
    and not SHOW_INFERENCE_SERVER_PII_OPTIONS
    and not SHOW_TRANSFORMERS_LLM_PII_DETECTION_OPTIONS
    and not SHOW_GLINER_PII_OPTIONS
):
    SHOW_LOCAL_PII_DETECTION_OPTIONS = True

local_pii_model_options = [NO_REDACTION_PII_OPTION]
aws_pii_model_options = list()

if SHOW_LOCAL_PII_DETECTION_OPTIONS:
    local_pii_model_options.append(LOCAL_PII_OPTION)

if SHOW_GLINER_PII_OPTIONS:
    local_pii_model_options.append(GLINER_PII_OPTION)

if SHOW_TRANSFORMERS_LLM_PII_DETECTION_OPTIONS:
    local_pii_model_options.append(LOCAL_TRANSFORMERS_LLM_PII_OPTION)

if SHOW_INFERENCE_SERVER_PII_OPTIONS:
    local_pii_model_options.append(INFERENCE_SERVER_PII_OPTION)

if SHOW_AWS_PII_DETECTION_OPTIONS:
    aws_pii_model_options.append(AWS_PII_OPTION)

if SHOW_AWS_BEDROCK_LLM_MODELS:
    aws_pii_model_options.append(AWS_LLM_PII_OPTION)

PII_DETECTION_MODELS = local_pii_model_options + aws_pii_model_options

if SHOW_AWS_TEXT_EXTRACTION_OPTIONS:
    DEFAULT_TEXT_EXTRACTION_MODEL = get_or_create_env_var(
        "DEFAULT_TEXT_EXTRACTION_MODEL", TEXTRACT_TEXT_EXTRACT_OPTION
    )
else:
    DEFAULT_TEXT_EXTRACTION_MODEL = get_or_create_env_var(
        "DEFAULT_TEXT_EXTRACTION_MODEL", SELECTABLE_TEXT_EXTRACT_OPTION
    )

# Validate that DEFAULT_TEXT_EXTRACTION_MODEL is in the available choices
# If not, fall back to the first available option
if DEFAULT_TEXT_EXTRACTION_MODEL not in TEXT_EXTRACTION_MODELS:
    if TEXT_EXTRACTION_MODELS:
        DEFAULT_TEXT_EXTRACTION_MODEL = TEXT_EXTRACTION_MODELS[0]
        print(
            f"Warning: DEFAULT_TEXT_EXTRACTION_MODEL was not in available choices. "
            f"Using '{DEFAULT_TEXT_EXTRACTION_MODEL}' instead."
        )
    else:
        # This should never happen, but provide a fallback
        DEFAULT_TEXT_EXTRACTION_MODEL = SELECTABLE_TEXT_EXTRACT_OPTION
        print("Warning: No text extraction models available. Using default option.")

if SHOW_AWS_PII_DETECTION_OPTIONS:
    DEFAULT_PII_DETECTION_MODEL = get_or_create_env_var(
        "DEFAULT_PII_DETECTION_MODEL", AWS_PII_OPTION
    )
else:
    DEFAULT_PII_DETECTION_MODEL = get_or_create_env_var(
        "DEFAULT_PII_DETECTION_MODEL", LOCAL_PII_OPTION
    )

# Validate that DEFAULT_PII_DETECTION_MODEL is in the available choices
# If not, fall back to the first available option
if DEFAULT_PII_DETECTION_MODEL not in PII_DETECTION_MODELS:
    if PII_DETECTION_MODELS:
        DEFAULT_PII_DETECTION_MODEL = PII_DETECTION_MODELS[0]
        print(
            f"Warning: DEFAULT_PII_DETECTION_MODEL was not in available choices. "
            f"Using '{DEFAULT_PII_DETECTION_MODEL}' instead."
        )
    else:
        # This should never happen, but provide a fallback
        DEFAULT_PII_DETECTION_MODEL = LOCAL_PII_OPTION
        print("Warning: No PII detection models available. Using default option.")

SHOW_PII_IDENTIFICATION_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_PII_IDENTIFICATION_OPTIONS", "True")
)

# LLM inference method for PII detection (similar to VLM options)
# Options: "aws-bedrock", "local", "inference-server", "azure-openai", "gemini"
CHOSEN_LLM_PII_INFERENCE_METHOD = get_or_create_env_var(
    "CHOSEN_LLM_PII_INFERENCE_METHOD", "aws-bedrock"
)  # Default to AWS Bedrock for backward compatibility

SHOW_LOCAL_LLM_PII_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_LOCAL_LLM_PII_OPTIONS", "False")
)  # Whether to show local LLM options for PII detection

SHOW_INFERENCE_SERVER_LLM_PII_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_INFERENCE_SERVER_LLM_PII_OPTIONS", "False")
)  # Whether to show inference-server options for PII detection

SHOW_AZURE_LLM_PII_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AZURE_LLM_PII_OPTIONS", "False")
)  # Whether to show Azure/OpenAI options for PII detection

SHOW_GEMINI_LLM_PII_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_GEMINI_LLM_PII_OPTIONS", "False")
)  # Whether to show Gemini options for PII detection

# Build list of available LLM inference methods for PII detection
LLM_PII_INFERENCE_METHODS = []  # Always available

if SHOW_LOCAL_LLM_PII_OPTIONS:
    LLM_PII_INFERENCE_METHODS.append("local")

if SHOW_INFERENCE_SERVER_LLM_PII_OPTIONS:
    LLM_PII_INFERENCE_METHODS.append("inference-server")

if SHOW_AZURE_LLM_PII_OPTIONS:
    LLM_PII_INFERENCE_METHODS.append("azure-openai")

if SHOW_GEMINI_LLM_PII_OPTIONS:
    LLM_PII_INFERENCE_METHODS.append("gemini")

if SHOW_AWS_PII_DETECTION_OPTIONS:
    LLM_PII_INFERENCE_METHODS.append("aws-bedrock")

# Create list of PII detection models for tabular redaction
TABULAR_PII_DETECTION_MODELS = PII_DETECTION_MODELS.copy()
if NO_REDACTION_PII_OPTION in TABULAR_PII_DETECTION_MODELS:
    TABULAR_PII_DETECTION_MODELS.remove(NO_REDACTION_PII_OPTION)

DEFAULT_TEXT_COLUMNS = get_or_create_env_var("DEFAULT_TEXT_COLUMNS", "[]")
DEFAULT_EXCEL_SHEETS = get_or_create_env_var("DEFAULT_EXCEL_SHEETS", "[]")

DEFAULT_TABULAR_ANONYMISATION_STRATEGY = get_or_create_env_var(
    "DEFAULT_TABULAR_ANONYMISATION_STRATEGY", "redact completely"
)

###
# LOCAL OCR MODEL OPTIONS
###


### VLM OPTIONS

SHOW_VLM_MODEL_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_VLM_MODEL_OPTIONS", "False")
)  # Whether to show the VLM model options in the UI

SELECTED_LOCAL_TRANSFORMERS_VLM_MODEL = get_or_create_env_var(
    "SELECTED_LOCAL_TRANSFORMERS_VLM_MODEL", "Qwen3.5-9B"
)  # Selected vision model. See tools/run_vlm.py for options.

# When True, use the same local transformers VLM model (e.g. Qwen3-VL-4B-Instruct) for LLM tasks (PII entity detection and document summarisation) as for VLM/OCR. Overrides LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE for local LLM.
USE_TRANSFORMERS_VLM_MODEL_AS_LLM = convert_string_to_boolean(
    get_or_create_env_var("USE_TRANSFORMERS_VLM_MODEL_AS_LLM", "False")
)

if SHOW_VLM_MODEL_OPTIONS:
    VLM_MODEL_OPTIONS = [
        SELECTED_LOCAL_TRANSFORMERS_VLM_MODEL,
    ]


MAX_NEW_TOKENS = int(
    get_or_create_env_var("MAX_NEW_TOKENS", "8192")
)  # Maximum number of tokens to generate

DEFAULT_MAX_NEW_TOKENS = int(
    get_or_create_env_var("DEFAULT_MAX_NEW_TOKENS", "8192")
)  # Default maximum number of tokens to generate

HYBRID_OCR_MAX_NEW_TOKENS = int(
    get_or_create_env_var("HYBRID_OCR_MAX_NEW_TOKENS", "1024")
)  # Maximum number of tokens to generate per line crop for hybrid OCR. Raised from 50: reasoning
# models (e.g. Qwen3.5) emit <think>...</think> tokens that consume the generation budget before
# producing any answer content, causing every line to return empty results at the old 50-token cap.

HYBRID_OCR_MAX_WORDS = int(
    get_or_create_env_var("HYBRID_OCR_MAX_WORDS", "50")
)  # Sanity-check: discard any hybrid OCR result whose word count exceeds this value. Kept at 50
# because a single text line should never legitimately contain more than ~50 words.

MAX_INPUT_TOKEN_LENGTH = int(
    get_or_create_env_var("MAX_INPUT_TOKEN_LENGTH", "32768")
)  # VLM only: maximum input/context tokens for vision-language models. Controls tokenizer cap, model max_position_embeddings (KV cache), and effective max_pixels (image size) so image+text fit. Set lower (e.g. 8192 or 16384) to reduce VRAM. Separate from LLM_CONTEXT_LENGTH.

ADD_VLM_BOUNDING_BOX_RULES = convert_string_to_boolean(
    get_or_create_env_var("ADD_VLM_BOUNDING_BOX_RULES", "True")
)  # Whether to add bounding box rules to the VLM prompt. Does not apply to Qwen models as they have already been trained in this coordinate system.

# How to interpret VLM OCR bounding-box arrays before scaling to pixels.
# - "auto": Gemma / Gemini / PaliGemma use native [y1, x1, y2, x2]; others [x1, y1, x2, y2]
# - "xyxy": always treat as [x1, y1, x2, y2] (Qwen / COCO)
# - "yxyx": always treat as [y1, x1, y2, x2] (Google / TensorFlow)
_VLM_BBOX_COORD_ORDER_RAW = (
    get_or_create_env_var("VLM_BBOX_COORD_ORDER", "auto").strip().lower()
)
if _VLM_BBOX_COORD_ORDER_RAW not in ("auto", "xyxy", "yxyx"):
    VLM_BBOX_COORD_ORDER = "auto"
else:
    VLM_BBOX_COORD_ORDER = _VLM_BBOX_COORD_ORDER_RAW

# Bedrock VLM OCR cost estimation (used when text extraction method is "AWS Bedrock VLM OCR - all PDF types")
BEDROCK_VLM_INPUT_COST = float(
    get_or_create_env_var(
        "BEDROCK_VLM_INPUT_COST", "1.13"
    )  # Based on Amazon Nova Pro input cost of $1.13 per million tokens
)  # USD per million input tokens for Bedrock VLM OCR cost estimate.
BEDROCK_VLM_OUTPUT_COST = float(
    get_or_create_env_var(
        "BEDROCK_VLM_OUTPUT_COST", "4.52"
    )  # Based on Amazon Nova Pro output cost of $4.52 per million tokens
)  # USD per million output tokens for Bedrock VLM OCR cost estimate.
BEDROCK_VLM_PIXELS_PER_INPUT_TOKEN = int(
    get_or_create_env_var("BEDROCK_VLM_PIXELS_PER_INPUT_TOKEN", "2500")
)  # Pixels (width*height) per input token; used with VLM_MAX_IMAGE_SIZE to estimate input tokens per page for cost calculation.

# Bedrock LLM cost estimation (used when PII identification method is "LLM (AWS Bedrock)")
BEDROCK_LLM_INPUT_COST = float(
    get_or_create_env_var("BEDROCK_LLM_INPUT_COST", "1.13")
)  # USD per million input tokens for Bedrock LLM (e.g. PII detection) cost estimate. Based on Amazon Nova Pro input cost of $1.13 per million tokens
BEDROCK_LLM_OUTPUT_COST = float(
    get_or_create_env_var("BEDROCK_LLM_OUTPUT_COST", "4.52")
)  # USD per million output tokens for Bedrock LLM cost estimate. Based on Amazon Nova Pro output cost of $4.52 per million tokens
BEDROCK_LLM_INPUT_TOKENS_PER_PAGE = int(
    get_or_create_env_var("BEDROCK_LLM_INPUT_TOKENS_PER_PAGE", "2000")
)  # Estimated input tokens per page for Bedrock LLM cost calculation.
BEDROCK_LLM_OUTPUT_TOKENS_PER_PAGE = int(
    get_or_create_env_var("BEDROCK_LLM_OUTPUT_TOKENS_PER_PAGE", "250")
)  # Estimated output tokens per page for Bedrock LLM cost calculation.

VLM_HYBRID_MIN_IMAGE_SIZE = int(
    get_or_create_env_var(
        "VLM_HYBRID_MIN_IMAGE_SIZE", "307200"
    )  # Equivalent to 300 pixels.
)  # Min pixels (width*height) for hybrid VLM line/crop OCR via _prepare_image_for_vlm(hybrid_vlm=True). Upscaled if below. Default 307200.

# When True, for hybrid PaddleOCR->VLM routes, resize/pad the full page to satisfy
# VLM hybrid min/max pixel and DPI constraints *before* running PaddleOCR.
# This makes Paddle's output bboxes align with the prepared page and reduces
# per-line VLM crop resizing work.
PREPARE_PAGE_FOR_HYBRID_VLM_BEFORE_PADDLE = convert_string_to_boolean(
    get_or_create_env_var("PREPARE_PAGE_FOR_HYBRID_VLM_BEFORE_PADDLE", "True")
)


VLM_MIN_IMAGE_SIZE = int(
    get_or_create_env_var("VLM_MIN_IMAGE_SIZE", "819200")
)  # Min pixels for full-page VLM via _prepare_image_for_vlm(hybrid_vlm=False). Upscaled if below. Default 819200. Hybrid crops use VLM_HYBRID_MIN_IMAGE_SIZE.

VLM_MAX_IMAGE_SIZE = int(
    get_or_create_env_var("VLM_MAX_IMAGE_SIZE", "1152000")
)  # Maximum total pixels (width * height) for images passed to VLM, as a multiple of 16*16 for Qwen3.5. Images with more pixels will be resized while maintaining aspect ratio. Default is 1152000 (1125*16*16).

VLM_MIN_DPI = float(
    get_or_create_env_var("VLM_MIN_DPI", "150.0")
)  # _prepare_image_for_vlm: reported DPI below this implies upscale (effective DPI = reported_dpi * scale).

VLM_MAX_DPI = float(
    get_or_create_env_var("VLM_MAX_DPI", "300.0")
)  # _prepare_image_for_vlm: reported DPI above this implies downscale. Bounds apply together with min/max pixels.

# Max image aspect ratio max(width/height, height/width) after white-padding for VLM inputs.
# Very long/thin hybrid line crops can exceed provider or model limits; padding keeps aspect within this ratio.
VLM_MAX_ASPECT_RATIO = float(get_or_create_env_var("VLM_MAX_ASPECT_RATIO", "10.0"))
if VLM_MAX_ASPECT_RATIO < 1.0:
    VLM_MAX_ASPECT_RATIO = 1.0

USE_FLASH_ATTENTION = convert_string_to_boolean(
    get_or_create_env_var("USE_FLASH_ATTENTION", "False")
)  # Requires a flash-attn wheel matching torch/CUDA/Python; otherwise sdpa is used.

QUANTISE_VLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("QUANTISE_VLM_MODELS", "False")
)  # Whether to use 4-bit quantisation (bitsandbytes) for VLM models. Only applies when SHOW_VLM_MODEL_OPTIONS is True.

OVERRIDE_VLM_REPO_ID = get_or_create_env_var(
    "OVERRIDE_VLM_REPO_ID", ""
)  # If set, overrides the Hugging Face repo ID or model path used for the selected VLM (e.g. local path or different repo). Leave empty for no override.

REPORT_VLM_OUTPUTS_TO_GUI = convert_string_to_boolean(
    get_or_create_env_var("REPORT_VLM_OUTPUTS_TO_GUI", "False")
)  # Whether to report VLM outputs to the GUI with info boxes as they are processed..

REPORT_LLM_OUTPUTS_TO_GUI = convert_string_to_boolean(
    get_or_create_env_var("REPORT_LLM_OUTPUTS_TO_GUI", "False")
)  # Whether to report streamed LLM outputs (local transformers or inference-server) to the GUI with gr.Info as they are processed.

OVERWRITE_EXISTING_OCR_RESULTS = convert_string_to_boolean(
    get_or_create_env_var("OVERWRITE_EXISTING_OCR_RESULTS", "False")
)  # If True, always create new OCR results instead of loading from existing JSON files

# VLM generation parameter defaults
# If empty, these will be None and model defaults will be used instead
VLM_SEED = get_or_create_env_var(
    "VLM_SEED", ""
)  # Random seed for VLM generation. If empty, no seed is set (non-deterministic). If set to an integer, generation will be deterministic.
if VLM_SEED and VLM_SEED.strip():
    VLM_SEED = int(VLM_SEED)
else:
    VLM_SEED = None

VLM_DEFAULT_TEMPERATURE = get_or_create_env_var(
    "VLM_DEFAULT_TEMPERATURE", ""
)  # Default temperature for VLM generation. If empty, model-specific defaults will be used.
if VLM_DEFAULT_TEMPERATURE and VLM_DEFAULT_TEMPERATURE.strip():
    VLM_DEFAULT_TEMPERATURE = float(VLM_DEFAULT_TEMPERATURE)
else:
    VLM_DEFAULT_TEMPERATURE = None

VLM_DEFAULT_TOP_P = get_or_create_env_var(
    "VLM_DEFAULT_TOP_P", ""
)  # Default top_p (nucleus sampling) for VLM generation. If empty, model-specific defaults will be used.
if VLM_DEFAULT_TOP_P and VLM_DEFAULT_TOP_P.strip():
    VLM_DEFAULT_TOP_P = float(VLM_DEFAULT_TOP_P)
else:
    VLM_DEFAULT_TOP_P = None

VLM_DEFAULT_MIN_P = get_or_create_env_var(
    "VLM_DEFAULT_MIN_P", ""
)  # Default min_p (minimum probability threshold) for VLM generation. If empty, model-specific defaults will be used.
if VLM_DEFAULT_MIN_P and VLM_DEFAULT_MIN_P.strip():
    VLM_DEFAULT_MIN_P = float(VLM_DEFAULT_MIN_P)
else:
    VLM_DEFAULT_MIN_P = None

VLM_DEFAULT_TOP_K = get_or_create_env_var(
    "VLM_DEFAULT_TOP_K", ""
)  # Default top_k for VLM generation. If empty, model-specific defaults will be used.
if VLM_DEFAULT_TOP_K and VLM_DEFAULT_TOP_K.strip():
    VLM_DEFAULT_TOP_K = int(VLM_DEFAULT_TOP_K)
else:
    VLM_DEFAULT_TOP_K = None

VLM_DEFAULT_REPETITION_PENALTY = get_or_create_env_var(
    "VLM_DEFAULT_REPETITION_PENALTY", ""
)  # Default repetition penalty for VLM generation. If empty, model-specific defaults will be used.
if VLM_DEFAULT_REPETITION_PENALTY and VLM_DEFAULT_REPETITION_PENALTY.strip():
    VLM_DEFAULT_REPETITION_PENALTY = float(VLM_DEFAULT_REPETITION_PENALTY)
else:
    VLM_DEFAULT_REPETITION_PENALTY = None

VLM_DEFAULT_DO_SAMPLE = get_or_create_env_var(
    "VLM_DEFAULT_DO_SAMPLE", "True"
)  # Default do_sample setting for VLM generation. If empty, model-specific defaults will be used. True means use sampling, False means use greedy decoding (do_sample=False).
if VLM_DEFAULT_DO_SAMPLE and VLM_DEFAULT_DO_SAMPLE.strip():
    VLM_DEFAULT_DO_SAMPLE = convert_string_to_boolean(VLM_DEFAULT_DO_SAMPLE)
else:
    VLM_DEFAULT_DO_SAMPLE = None

VLM_DEFAULT_STREAM = get_or_create_env_var(
    "VLM_DEFAULT_STREAM", "True"
)  # Default stream setting for VLM generation. If empty, model-specific defaults will be used. True means stream the response, False means return the response as a single string.
if VLM_DEFAULT_STREAM and VLM_DEFAULT_STREAM.strip():
    VLM_DEFAULT_STREAM = convert_string_to_boolean(VLM_DEFAULT_STREAM)
else:
    VLM_DEFAULT_STREAM = None

VLM_DEFAULT_PRESENCE_PENALTY = get_or_create_env_var(
    "VLM_DEFAULT_PRESENCE_PENALTY", ""
)  # Default presence penalty for VLM generation. If empty, model-specific defaults will be used.
if VLM_DEFAULT_PRESENCE_PENALTY and VLM_DEFAULT_PRESENCE_PENALTY.strip():
    VLM_DEFAULT_PRESENCE_PENALTY = float(VLM_DEFAULT_PRESENCE_PENALTY)
else:
    VLM_DEFAULT_PRESENCE_PENALTY = None

VLM_DISABLE_QWEN3_5_THINKING = convert_string_to_boolean(
    get_or_create_env_var("VLM_DISABLE_QWEN3_5_THINKING", "True")
)  # Disable Qwen 3.5/3.6/3.8 thinking for local transformers VLM OCR. Must be passed as
# enable_thinking=False to apply_chat_template (Qwen3.8 defaults thinking on with
# reasoning_effort=xhigh). If thinking is left on, reasoning often consumes MAX_NEW_TOKENS
# and the JSON OCR payload is truncated, producing empty OCR CSVs.

# Suffix appended to the generation prompt when Qwen3.5 thinking is disabled (used in run_vlm and llm_funcs).
VLM_QWEN3_5_NOTHINK_SUFFIX = "<think></think>"

INFERENCE_SERVER_DISABLE_THINKING = convert_string_to_boolean(
    get_or_create_env_var("INFERENCE_SERVER_DISABLE_THINKING", "False")
)  # When True, passes chat_template_kwargs={"enable_thinking": false} in every inference-server VLM
# API request. This is the vLLM-native equivalent of VLM_DISABLE_QWEN3_5_THINKING for the
# inference-server path: vLLM applies the Qwen3/Qwen3.5 chat template server-side and honours this
# flag to skip <think>...</think> generation entirely. Eliminates thinking-token overhead and avoids
# the need to raise HYBRID_OCR_MAX_NEW_TOKENS to accommodate reasoning budgets.


### Local OCR model - Tesseract vs PaddleOCR
DEFAULT_LOCAL_OCR_MODEL = get_or_create_env_var(
    "DEFAULT_LOCAL_OCR_MODEL", "tesseract"
)  # Choose the engine for local OCR: "tesseract", "paddle", "hybrid-paddle", "hybrid-vlm", "hybrid-paddle-vlm", "hybrid-paddle-inference-server", "vlm", "inference-server"

SHOW_OCR_GUI_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_OCR_GUI_OPTIONS", "True")
)

SHOW_LOCAL_OCR_MODEL_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_LOCAL_OCR_MODEL_OPTIONS", "True")
)

SHOW_PADDLE_MODEL_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_PADDLE_MODEL_OPTIONS", "False")
)

SHOW_INFERENCE_SERVER_VLM_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_INFERENCE_SERVER_VLM_OPTIONS", "False")
)

SHOW_INFERENCE_SERVER_VLM_MODEL_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_INFERENCE_SERVER_VLM_MODEL_OPTIONS", "False")
)

SHOW_HYBRID_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_HYBRID_MODELS", "False")
)

LOCAL_OCR_MODEL_OPTIONS = ["tesseract"]

CHOSEN_LOCAL_MODEL_INTRO_TEXT = get_or_create_env_var(
    "CHOSEN_LOCAL_MODEL_INTRO_TEXT",
    """Choose a local OCR model. "tesseract" is the default and will work for documents with clear typed text. """,
)

PADDLE_OCR_INTRO_TEXT = get_or_create_env_var(
    "PADDLE_OCR_INTRO_TEXT",
    """"paddle" is more accurate for text extraction where the text is not clear or well-formatted, but word-level extract is not natively supported, and so word bounding boxes will be inaccurate. """,
)

PADDLE_OCR_HYBRID_INTRO_TEXT = get_or_create_env_var(
    "PADDLE_OCR_HYBRID_INTRO_TEXT",
    """"hybrid-paddle" will do the first pass with Tesseract, and the second with PaddleOCR. """,
)

VLM_OCR_INTRO_TEXT = get_or_create_env_var(
    "VLM_OCR_INTRO_TEXT",
    """"vlm" will call the chosen vision model (VLM) to return a structured json output that is then parsed into word-level bounding boxes. """,
)

VLM_OCR_HYBRID_INTRO_TEXT = get_or_create_env_var(
    "VLM_OCR_HYBRID_INTRO_TEXT",
    """"hybrid-vlm" is a combination of Tesseract for OCR, and a second pass with the chosen vision model (VLM). """,
)

INFERENCE_SERVER_OCR_INTRO_TEXT = get_or_create_env_var(
    "INFERENCE_SERVER_OCR_INTRO_TEXT",
    """"inference-server" will call an external inference-server API to perform OCR using a vision model hosted remotely. """,
)

HYBRID_PADDLE_VLM_INTRO_TEXT = get_or_create_env_var(
    "HYBRID_PADDLE_VLM_INTRO_TEXT",
    """"hybrid-paddle-vlm" is a combination of PaddleOCR with the chosen VLM.""",
)

HYBRID_PADDLE_INFERENCE_SERVER_INTRO_TEXT = get_or_create_env_var(
    "HYBRID_PADDLE_INFERENCE_SERVER_INTRO_TEXT",
    """"hybrid-paddle-inference-server" is a combination of PaddleOCR with an external inference-server API.""",
)

paddle_options = ["paddle"]
# if SHOW_HYBRID_MODELS:
#     paddle_options.append("hybrid-paddle")
if SHOW_PADDLE_MODEL_OPTIONS:
    LOCAL_OCR_MODEL_OPTIONS.extend(paddle_options)
    CHOSEN_LOCAL_MODEL_INTRO_TEXT += PADDLE_OCR_INTRO_TEXT
    # if SHOW_HYBRID_MODELS:
    #     CHOSEN_LOCAL_MODEL_INTRO_TEXT += PADDLE_OCR_HYBRID_INTRO_TEXT

vlm_options = ["vlm"]
# if SHOW_HYBRID_MODELS:
#     vlm_options.append("hybrid-vlm")
if SHOW_VLM_MODEL_OPTIONS:
    LOCAL_OCR_MODEL_OPTIONS.extend(vlm_options)
    CHOSEN_LOCAL_MODEL_INTRO_TEXT += VLM_OCR_INTRO_TEXT
    # if SHOW_HYBRID_MODELS:
    #     CHOSEN_LOCAL_MODEL_INTRO_TEXT += VLM_OCR_HYBRID_INTRO_TEXT

if SHOW_PADDLE_MODEL_OPTIONS and SHOW_VLM_MODEL_OPTIONS and SHOW_HYBRID_MODELS:
    LOCAL_OCR_MODEL_OPTIONS.append("hybrid-paddle-vlm")
    CHOSEN_LOCAL_MODEL_INTRO_TEXT += HYBRID_PADDLE_VLM_INTRO_TEXT

if (
    SHOW_PADDLE_MODEL_OPTIONS
    and SHOW_INFERENCE_SERVER_VLM_OPTIONS
    and SHOW_HYBRID_MODELS
):
    LOCAL_OCR_MODEL_OPTIONS.append("hybrid-paddle-inference-server")
    CHOSEN_LOCAL_MODEL_INTRO_TEXT += HYBRID_PADDLE_INFERENCE_SERVER_INTRO_TEXT

inference_server_options = ["inference-server"]
if SHOW_INFERENCE_SERVER_VLM_OPTIONS:
    LOCAL_OCR_MODEL_OPTIONS.extend(inference_server_options)
    CHOSEN_LOCAL_MODEL_INTRO_TEXT += INFERENCE_SERVER_OCR_INTRO_TEXT

# Cloud VLM options
if SHOW_BEDROCK_VLM_MODELS:
    LOCAL_OCR_MODEL_OPTIONS.append("bedrock-vlm")

if SHOW_GEMINI_VLM_MODELS:
    LOCAL_OCR_MODEL_OPTIONS.append("gemini-vlm")

if SHOW_AZURE_OPENAI_VLM_MODELS:
    LOCAL_OCR_MODEL_OPTIONS.append("azure-openai-vlm")

# Inference-server API configuration
INFERENCE_SERVER_API_URL = get_or_create_env_var(
    "INFERENCE_SERVER_API_URL", "http://localhost:8080"
)  # Base URL of the inference-server API

INFERENCE_SERVER_MODEL_NAME = get_or_create_env_var(
    "INFERENCE_SERVER_MODEL_NAME", ""
)  # Optional model name to use. If empty, uses the default model on the server

INFERENCE_SERVER_TIMEOUT = int(
    get_or_create_env_var("INFERENCE_SERVER_TIMEOUT", "300")
)  # Timeout in seconds for API requests

INFERENCE_SERVER_API_KEY = get_or_create_env_var(
    "INFERENCE_SERVER_API_KEY", ""
)  # Optional Bearer token for inference-server APIs that require auth (e.g. the Hugging Face router at https://router.huggingface.co/v1 with a HF token)


def get_inference_server_api_key() -> str:
    """Return the inference-server API key, read at call time.

    Reads the environment first so per-run overrides take effect even though
    consumer modules import config values by value at import time.
    """
    return os.environ.get("INFERENCE_SERVER_API_KEY") or INFERENCE_SERVER_API_KEY


def is_huggingface_router_url(api_url: str) -> bool:
    """True when *api_url* points at Hugging Face's OpenAI-compatible inference router.

    The router (https://router.huggingface.co/v1) requires an Authorization
    header and an explicit ``model`` field, and rejects server-specific sampling
    fields, so callers use this to switch to a strict OpenAI payload.
    """
    if not api_url:
        return False
    try:
        host = (urllib.parse.urlparse(str(api_url)).hostname or "").lower()
    except Exception:
        return False
    return host == "router.huggingface.co" or host.endswith(".huggingface.co")


DEFAULT_INFERENCE_SERVER_VLM_MODEL = get_or_create_env_var(
    "DEFAULT_INFERENCE_SERVER_VLM_MODEL", "qwen_3_8_27b"
)  # Default model name for inference-server VLM API calls. If empty, uses INFERENCE_SERVER_MODEL_NAME or server default

DEFAULT_INFERENCE_SERVER_PII_MODEL = get_or_create_env_var(
    "DEFAULT_INFERENCE_SERVER_PII_MODEL", "qwen_3_8_27b"
)  # Default model name for inference-server PII detection API calls. If empty, uses INFERENCE_SERVER_MODEL_NAME, CHOSEN_INFERENCE_SERVER_PII_MODEL, or server default

MODEL_CACHE_PATH = get_or_create_env_var("MODEL_CACHE_PATH", "./model_cache")
MODEL_CACHE_PATH = ensure_folder_within_app_directory(MODEL_CACHE_PATH)


HYBRID_OCR_CONFIDENCE_THRESHOLD = int(
    get_or_create_env_var("HYBRID_OCR_CONFIDENCE_THRESHOLD", "95")
)  # The tesseract confidence threshold under which the text will be passed to PaddleOCR for re-extraction using the hybrid OCR method.

HYBRID_OCR_PADDING = int(
    get_or_create_env_var("HYBRID_OCR_PADDING", "5")
)  # The padding (in pixels) to add to the text when passing it to PaddleOCR for re-extraction using the hybrid OCR method.

# Hybrid Textract + Bedrock VLM: when active and AWS Textract is selected, lines with low average confidence are re-analyzed with Bedrock VLM and replaced.
HYBRID_TEXTRACT_BEDROCK_VLM = convert_string_to_boolean(
    get_or_create_env_var("HYBRID_TEXTRACT_BEDROCK_VLM", "False")
)
HYBRID_TEXTRACT_BEDROCK_VLM_CONFIDENCE_THRESHOLD = int(
    get_or_create_env_var(
        "HYBRID_TEXTRACT_BEDROCK_VLM_CONFIDENCE_THRESHOLD",
        str(HYBRID_OCR_CONFIDENCE_THRESHOLD),
    )
)  # Line average confidence below this (0-100) triggers Bedrock VLM re-extraction.
HYBRID_TEXTRACT_BEDROCK_VLM_PADDING = int(
    get_or_create_env_var(
        "HYBRID_TEXTRACT_BEDROCK_VLM_PADDING", str(HYBRID_OCR_PADDING)
    )
)  # Padding (pixels) around line crop when calling Bedrock VLM.

TESSERACT_WORD_LEVEL_OCR = convert_string_to_boolean(
    get_or_create_env_var("TESSERACT_WORD_LEVEL_OCR", "True")
)  # Whether to use Tesseract word-level OCR.

TESSERACT_SEGMENTATION_LEVEL = int(
    get_or_create_env_var("TESSERACT_SEGMENTATION_LEVEL", "11")
)  # Tesseract segmentation level: PSM level to use for Tesseract OCR

CONVERT_LINE_TO_WORD_LEVEL = convert_string_to_boolean(
    get_or_create_env_var("CONVERT_LINE_TO_WORD_LEVEL", "True")
)  # Whether to convert paddle line-level OCR results to word-level for better precision

# Local OCR reading order:
# - "column": multi-column aware ordering + our line grouping heuristics (word->line)
# - "legacy": global top-left sort + legacy y-threshold line grouping
# - "paddle_native": when using Paddle OCR, preserve Paddle's native line boxes and
#   assign line numbers directly from them (still column-aware ordering).
LOCAL_OCR_READING_ORDER = (
    get_or_create_env_var("LOCAL_OCR_READING_ORDER", "column").strip().lower()
)
if LOCAL_OCR_READING_ORDER not in ("column", "legacy", "paddle_native"):
    LOCAL_OCR_READING_ORDER = "column"

OCR_FULL_SPAN_WIDTH_RATIO = float(
    get_or_create_env_var("OCR_FULL_SPAN_WIDTH_RATIO", "0.6")
)  # Box width / page width above this is treated as a full-width line (header/footer).

OCR_COLUMN_GAP_MIN_FRACTION = float(
    get_or_create_env_var("OCR_COLUMN_GAP_MIN_FRACTION", "0.08")  # was 0.04
)  # Minimum horizontal gap (fraction of page width) between x-center clusters.

OCR_COLUMN_GUTTER_MIN_FRACTION = float(
    get_or_create_env_var("OCR_COLUMN_GUTTER_MIN_FRACTION", "0.08")  # was 0.04
)  # Min horizontal gap between boxes on the same text row to treat as multi-column.

OCR_COLUMN_MIN_GUTTER_ROWS = int(
    get_or_create_env_var("OCR_COLUMN_MIN_GUTTER_ROWS", "3")
)  # Min number of text rows that must each show a side-by-side gutter before the page
# is classified as multi-column.  A single header band (logo left, title right) has
# only 1 gutter row and must not trigger column mode for the whole page body.

OCR_COLUMN_MAX_BOX_HEIGHT_RATIO = float(
    get_or_create_env_var("OCR_COLUMN_MAX_BOX_HEIGHT_RATIO", "4.0")
)  # A box is excluded from gutter detection if its height exceeds this multiple of the
# median box height on the page.  Image regions / city-seal placeholders misdetected
# as text typically have heights 10-20× the median and would otherwise create false
# gutter rows that trigger column mode on single-column pages.

OCR_COLUMN_MAX_CONSECUTIVE_GUTTER_GAP = float(
    get_or_create_env_var("OCR_COLUMN_MAX_CONSECUTIVE_GUTTER_GAP", "0.1")  # was 0.06
)  # Maximum y-gap (as fraction of page height) between adjacent gutter rows that are
# still considered part of the same consecutive cluster.  Gutter rows separated by more
# than this gap (e.g. a header at y=0.07 and signatures at y=0.81) belong to distinct
# layout regions and must not be counted together against min_gutter_rows.

OCR_COLUMN_FOOTER_ZONE_FRACTION = float(
    get_or_create_env_var("OCR_COLUMN_FOOTER_ZONE_FRACTION", "0.75")
)  # A cluster of gutter rows whose topmost row starts at or beyond this fraction of page
# height is treated as a footer/signature block and must not trigger column mode on its
# own.  Prevents two side-by-side signature blocks from forcing column-major reading
# order on the single-column body text above them.

OCR_COLUMN_SUBGUTTER_MIN_FRACTION = float(
    get_or_create_env_var("OCR_COLUMN_SUBGUTTER_MIN_FRACTION", "0.03")  # was 0.015
)  # Fine-grained gutter threshold used inside assign_layout_boxes (after the page is already
# confirmed multi-column) to detect narrow sub-column boundaries that the standard
# OCR_COLUMN_GUTTER_MIN_FRACTION (0.04) would miss (e.g. a 1.9 % gutter on a two-page spread).

OCR_LINE_SPLIT_GAP_FRACTION = float(
    get_or_create_env_var("OCR_LINE_SPLIT_GAP_FRACTION", "0.1")  # was 0.025
)  # When merging word-level boxes into lines, a horizontal gap between adjacent boxes
# that exceeds this fraction of page width forces a new line (build-time rightward gap)
# or triggers a post-processing split (_finalize_line) even when both boxes share the
# same y-band.  Prevents words from different columns or side-by-side elements from
# being concatenated into one line.
# Typical inter-word spacing is 0.005–0.015 (well below this threshold).
# The threshold must be smaller than the narrowest real column gutter (~0.030 for the
# Lambeth foreword two-page spread) yet large enough to avoid splitting normal text.
# Typical inter-word spacing for OCR word-level boxes is 0.003–0.010; the next
# threshold tier is the narrowest column gutter observed (~0.020–0.030).
# 0.025 (2.5 %) provides safe headroom above word spacing and catches the ~0.030+
# gutters in multi-column documents.

OCR_LINE_Y_THRESHOLD_FRACTION = float(
    get_or_create_env_var("OCR_LINE_Y_THRESHOLD_FRACTION", "0.013")  # was 0.013
)  # Vertical alignment tolerance as a fraction of page height.  Two word-level boxes
# whose tops differ by less than this fraction are treated as belonging to the same
# logical text row.  0.013 (1.3 %) is chosen to stay below the ~0.014 row spacing of
# tightly-set 10 pt body text while still
# being well above typical within-row top jitter (< 0.005).  For normalised 0-1
# coordinates page_height=1.0, so the fraction doubles as the absolute threshold.

OCR_LINE_Y_THRESHOLD_MIN_PX = float(
    get_or_create_env_var("OCR_LINE_Y_THRESHOLD_MIN_PX", "12")
)  # Minimum vertical alignment tolerance in pixels.

PADDLE_PRESERVE_LINE_BOXES = convert_string_to_boolean(
    get_or_create_env_var("PADDLE_PRESERVE_LINE_BOXES", "False")
)  # Keep Paddle line boxes (skip word split + regrouping) when using Paddle OCR.

SPACES_ZERO_GPU = convert_string_to_boolean(
    get_or_create_env_var("SPACES_ZERO_GPU", "False")
)  # Set by Hugging Face ZeroGPU runtime.

LOAD_PADDLE_AT_STARTUP = convert_string_to_boolean(
    get_or_create_env_var(
        "LOAD_PADDLE_AT_STARTUP",
        "True" if SPACES_ZERO_GPU is True else "False",
    )
)  # Eager PaddleOCR init at import (skipped on ZeroGPU main process; loads in @spaces.GPU worker).

# PaddleOCR device for transformers backend, e.g. cpu, gpu, gpu:0 (default gpu:0 on ZeroGPU / CUDA).
PADDLE_DEVICE = get_or_create_env_var(
    "PADDLE_DEVICE",
    "gpu:0" if os.environ.get("SPACES_ZERO_GPU") else "",
).strip()

PADDLE_USE_TEXTLINE_ORIENTATION = convert_string_to_boolean(
    get_or_create_env_var("PADDLE_USE_TEXTLINE_ORIENTATION", "False")
)

PADDLE_DET_DB_UNCLIP_RATIO = float(
    get_or_create_env_var("PADDLE_DET_DB_UNCLIP_RATIO", "1.2")
)

SAVE_EXAMPLE_HYBRID_IMAGES = convert_string_to_boolean(
    get_or_create_env_var("SAVE_EXAMPLE_HYBRID_IMAGES", "False")
)  # Whether to save example images of Tesseract vs PaddleOCR re-extraction in hybrid OCR mode.

SAVE_TEXTRACT_BEDROCK_HYBRID_EXAMPLES = convert_string_to_boolean(
    get_or_create_env_var("SAVE_TEXTRACT_BEDROCK_HYBRID_EXAMPLES", "False")
)  # When True, save example crop images and a log of prompt/response for each Textract+Bedrock VLM hybrid inference attempt.

SAVE_PAGE_OCR_VISUALISATIONS = convert_string_to_boolean(
    get_or_create_env_var("SAVE_PAGE_OCR_VISUALISATIONS", "False")
)  # Whether to save visualisations of Tesseract, PaddleOCR, and Textract bounding boxes.

INCLUDE_OCR_VISUALISATION_IN_OUTPUT_FILES = convert_string_to_boolean(
    get_or_create_env_var("INCLUDE_OCR_VISUALISATION_IN_OUTPUT_FILES", "True")
)  # Whether to include OCR visualisation outputs in the final output file list returned by choose_and_run_redactor.

SAVE_WORD_SEGMENTER_OUTPUT_IMAGES = convert_string_to_boolean(
    get_or_create_env_var("SAVE_WORD_SEGMENTER_OUTPUT_IMAGES", "False")
)  # Whether to save output images from the word segmenter.

# Model storage paths for Lambda compatibility
PADDLE_MODEL_PATH = get_or_create_env_var(
    "PADDLE_MODEL_PATH", ""
)  # Directory for PaddleOCR model storage. Uses default location if not set.
if PADDLE_MODEL_PATH:
    PADDLE_MODEL_PATH = ensure_folder_within_app_directory(PADDLE_MODEL_PATH)

PADDLE_FONT_PATH = get_or_create_env_var(
    "PADDLE_FONT_PATH", ""
)  # Custom font path for PaddleOCR. If empty, will attempt to use system fonts to avoid downloading simfang.ttf/PingFang-SC-Regular.ttf.
if PADDLE_FONT_PATH:
    PADDLE_FONT_PATH = ensure_folder_within_app_directory(PADDLE_FONT_PATH)

SPACY_MODEL_PATH = get_or_create_env_var(
    "SPACY_MODEL_PATH", ""
)  # Directory for spaCy model storage. Uses default location if not set.
if SPACY_MODEL_PATH:
    SPACY_MODEL_PATH = ensure_folder_within_app_directory(SPACY_MODEL_PATH)

PREPROCESS_LOCAL_OCR_IMAGES = get_or_create_env_var(
    "PREPROCESS_LOCAL_OCR_IMAGES", "True"
)  # Whether to try and preprocess images before extracting text. NOTE: I have found in testing that this doesn't necessarily imporove results, and greatly slows down extraction.

SAVE_PREPROCESS_IMAGES = convert_string_to_boolean(
    get_or_create_env_var("SAVE_PREPROCESS_IMAGES", "False")
)  # Whether to save the pre-processed images.

SAVE_VLM_INPUT_IMAGES = convert_string_to_boolean(
    get_or_create_env_var("SAVE_VLM_INPUT_IMAGES", "False")
)  # Whether to save input images sent to VLM OCR for debugging.

### LLM options
SHOW_AWS_API_KEYS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AWS_API_KEYS", "False")
)
# Gemini settings
SHOW_GEMINI_LLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_GEMINI_LLM_MODELS", "False")
)
GEMINI_API_KEY = get_or_create_env_var("GEMINI_API_KEY", "")
# Azure/OpenAI AI Inference settings
SHOW_AZURE_LLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AZURE_LLM_MODELS", "False")
)
AZURE_OPENAI_API_KEY = get_or_create_env_var("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_INFERENCE_ENDPOINT = get_or_create_env_var(
    "AZURE_OPENAI_INFERENCE_ENDPOINT", ""
)

SHOW_INFERENCE_SERVER_LLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_INFERENCE_SERVER_LLM_MODELS", "False")
)
INFERENCE_SERVER_API_URL = get_or_create_env_var(
    "INFERENCE_SERVER_API_URL", str(INFERENCE_SERVER_API_URL)
)


def apply_inference_server_api_url_override(url: str) -> None:
    """Rebind ``INFERENCE_SERVER_API_URL`` to *url* for the current process.

    Consumer modules do ``from tools.config import INFERENCE_SERVER_API_URL``,
    binding the value at import time, so updating the env var or this module
    alone would not reach them. Rebind the module global in every loaded
    consumer (any module whose file lives beside this one, plus the app-level
    entry points) so a per-run URL override takes effect regardless of import
    order.
    """
    global INFERENCE_SERVER_API_URL
    url = (url or "").strip()
    if not url:
        return
    INFERENCE_SERVER_API_URL = url
    os.environ["INFERENCE_SERVER_API_URL"] = url

    import sys

    tools_dir = Path(__file__).resolve().parent
    for name, module in list(sys.modules.items()):
        if module is None or name == __name__:
            continue
        if not hasattr(module, "INFERENCE_SERVER_API_URL"):
            continue
        mod_file = getattr(module, "__file__", None)
        in_tools = bool(mod_file) and Path(mod_file).resolve().parent == tools_dir
        if in_tools or name in ("app", "cli_redact", "lambda_entrypoint"):
            try:
                setattr(module, "INFERENCE_SERVER_API_URL", url)
            except Exception:
                pass


# Build up options for models
model_full_names = list()
model_short_names = list()
model_source = list()

# Local Transformers LLM PII Detection Model Configuration
# See below for the list of accepted models
LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = get_or_create_env_var(
    "LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE", "Qwen 3.5 9B"
)
LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = get_or_create_env_var(
    "LOCAL_TRANSFORMERS_LLM_PII_REPO_ID", "Qwen/Qwen3.5-9B"
)  # Hugging Face repository ID for PII detection model


# When USE_TRANSFORMERS_VLM_MODEL_AS_LLM is True, register the VLM model as a Local option so LLM entity detection can use it
if (
    USE_TRANSFORMERS_VLM_MODEL_AS_LLM
    and SHOW_VLM_MODEL_OPTIONS
    and SELECTED_LOCAL_TRANSFORMERS_VLM_MODEL
):
    if SELECTED_LOCAL_TRANSFORMERS_VLM_MODEL not in model_full_names:
        model_full_names.append(SELECTED_LOCAL_TRANSFORMERS_VLM_MODEL)
        model_short_names.append(SELECTED_LOCAL_TRANSFORMERS_VLM_MODEL)
        model_source.append("Local")

# HF token may or may not be needed for downloading models from Hugging Face
HF_TOKEN = get_or_create_env_var("HF_TOKEN", "")

LOAD_TRANSFORMERS_LLM_PII_MODEL_AT_START = convert_string_to_boolean(
    get_or_create_env_var("LOAD_TRANSFORMERS_LLM_PII_MODEL_AT_START", "False")
)

LOAD_TRANSFORMERS_VLM_MODEL_AT_START = convert_string_to_boolean(
    get_or_create_env_var("LOAD_TRANSFORMERS_VLM_MODEL_AT_START", "True")
)

MULTIMODAL_PROMPT_FORMAT = convert_string_to_boolean(
    get_or_create_env_var("MULTIMODAL_PROMPT_FORMAT", "False")
)

GEMMA3_12B_REPO_ID = get_or_create_env_var(
    "GEMMA3_12B_REPO_TRANSFORMERS_ID", "unsloth/gemma-3-12b-it-bnb-4bit"
)
GEMMA3_27B_REPO_ID = get_or_create_env_var(
    "GEMMA3_27B_REPO_TRANSFORMERS_ID", "unsloth/gemma-3-27b-it-bnb-4bit"
)
GPT_OSS_REPO_ID = get_or_create_env_var("GPT_OSS_REPO_ID", "openai/GPT-OSS 20B")

MINISTRAL_3_14B_INST_REPO_ID = get_or_create_env_var(
    "MINISTRAL_3_14B_INST_REPO_TRANSFORMERS_ID",
    "mistralai/Ministral-3-14B-Instruct-2512",
)

# Qwen 3.0 model repo IDs (8B through 27B, from run_vlm.py)
QWEN3_8B_INST_REPO_ID = get_or_create_env_var(
    "QWEN3_8B_INST_REPO_TRANSFORMERS_ID", "Qwen/Qwen3-VL-8B-Instruct"
)

# Qwen 3.5 model repo IDs (9B through 122B, from run_vlm.py)
QWEN35_08B_REPO_ID = get_or_create_env_var(
    "QWEN35_08B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-0.8B"
)
QWEN35_2B_REPO_ID = get_or_create_env_var(
    "QWEN35_2B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-2B"
)
QWEN35_4B_REPO_ID = get_or_create_env_var(
    "QWEN35_4B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-4B"
)
QWEN35_9B_REPO_ID = get_or_create_env_var(
    "QWEN35_9B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-9B"
)

QWEN35_27B_REPO_ID = get_or_create_env_var(
    "QWEN35_27B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-27B"
)
QWEN35_27B_BNB_4BIT_REPO_ID = get_or_create_env_var(
    "QWEN35_27B_BNB_4BIT_REPO_TRANSFORMERS_ID", "bertbobson/Qwen3.5-27B-bnb-4bit"
)
QWEN35_35B_A3B_REPO_ID = get_or_create_env_var(
    "QWEN35_35B_A3B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-35B-A3B"
)
QWEN36_27B_REPO_ID = get_or_create_env_var(
    "QWEN36_27B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.6-27B"
)
QWEN36_27B_BNB_4BIT_REPO_ID = get_or_create_env_var(
    "QWEN36_27B_BNB_4BIT_REPO_TRANSFORMERS_ID", "samajlouis/Qwen3.6-27B-bnb-nf4"
)
QWEN36_35B_A3B_REPO_ID = get_or_create_env_var(
    "QWEN36_35B_A3B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-35B-A3B"
)
QWEN38_27B_REPO_ID = get_or_create_env_var(
    "QWEN38_27B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.8-27B"
)
QWEN38_27B_BNB_4BIT_REPO_ID = get_or_create_env_var(
    "QWEN38_27B_BNB_4BIT_REPO_TRANSFORMERS_ID", "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
)

QWEN35_122B_A10B_REPO_ID = get_or_create_env_var(
    "QWEN35_122B_A10B_REPO_TRANSFORMERS_ID", "Qwen/Qwen3.5-122B-A10B"
)

NVIDIA_NEMOTRON_30B_A3B_REPO_ID = get_or_create_env_var(
    "NVIDIA_NEMOTRON_30B_A3B_REPO_TRANSFORMERS_ID",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
)

GEMMA4_31B_BNB_REPO_ID = get_or_create_env_var(
    "GEMMA4_31B_BNB_REPO_TRANSFORMERS_ID", "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"
)

GEMMA4_12B_BNB_REPO_ID = get_or_create_env_var(
    "GEMMA4_12B_BNB_REPO_TRANSFORMERS_ID", "unsloth/gemma-4-12b-it"
)

MUSE_GLIMMER_15_30B_REPO_ID = get_or_create_env_var(
    "MUSE_GLIMMER_15_30B_REPO_TRANSFORMERS_ID", "meta-models/Muse-Glimmer-1.5-30B"
)
if LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE:
    # Rename LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE for display on GUI
    model_choice_lower = LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE.lower()

    if (
        "gemma-3-12b" in model_choice_lower
        or "gemma3-12b" in model_choice_lower
        or GEMMA3_12B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = GEMMA3_12B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Gemma 3 12B"
    elif (
        "gemma-3-27b" in model_choice_lower
        or "gemma3-27b" in model_choice_lower
        or GEMMA3_27B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = GEMMA3_27B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Gemma 3 27B"
    elif "gpt-oss" in model_choice_lower or GPT_OSS_REPO_ID in model_choice_lower:
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = GPT_OSS_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "GPT-OSS 20B"
    elif (
        "ministral-3-14b-instruct" in model_choice_lower
        or MINISTRAL_3_14B_INST_REPO_ID in model_choice_lower
        or "ministral3-14b-instruct" in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = MINISTRAL_3_14B_INST_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Ministral 3 14B Instruct"
    elif (
        "qwen3-8b-instruct" in model_choice_lower
        or QWEN3_8B_INST_REPO_ID in model_choice_lower
        or "qwen-3-8b-instruct" in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN3_8B_INST_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3 8B Instruct"
    elif (
        "qwen3.5-0.8b" in model_choice_lower
        or "qwen-3.5-0.8b" in model_choice_lower
        or QWEN35_08B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_08B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 0.8B"
    elif (
        "qwen3.5-2b" in model_choice_lower
        or "qwen-3.5-2b" in model_choice_lower
        or QWEN35_2B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_2B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 2B"
    elif (
        "qwen3.5-4b" in model_choice_lower
        or "qwen-3.5-4b" in model_choice_lower
        or QWEN35_4B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_4B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 4B"
    elif (
        "qwen3.5-9b" in model_choice_lower
        or "qwen-3.5-9b" in model_choice_lower
        or QWEN35_9B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_9B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 9B"
    elif (
        "qwen3.5-27b-bnb" in model_choice_lower
        or QWEN35_27B_BNB_4BIT_REPO_ID in model_choice_lower
        or "qwen3.5-27b-4bit" in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_27B_BNB_4BIT_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 27B (4-bit)"
    elif (
        "qwen3.5-27b" in model_choice_lower
        or "qwen-3.5-27b" in model_choice_lower
        or QWEN35_27B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_27B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 27B"
    elif (
        "qwen3.5-35b" in model_choice_lower
        or "qwen-3.5-35b" in model_choice_lower
        or QWEN35_35B_A3B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_35B_A3B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 35B-A3B"
    elif (
        "qwen3.6-27b-bnb" in model_choice_lower
        or QWEN36_27B_BNB_4BIT_REPO_ID in model_choice_lower
        or "qwen3.6-27b-4bit" in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN36_27B_BNB_4BIT_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.6 27B (4-bit)"
    elif (
        "qwen3.6-27b" in model_choice_lower
        or "qwen-3.6-27b" in model_choice_lower
        or QWEN36_27B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN36_27B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.6 27B"
    elif (
        "qwen3.8-27b-bnb" in model_choice_lower
        or QWEN38_27B_BNB_4BIT_REPO_ID in model_choice_lower
        or "qwen3.8-27b-4bit" in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN38_27B_BNB_4BIT_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.8 27B (4-bit)"
    elif (
        "qwen3.8-27b" in model_choice_lower
        or "qwen-3.8-27b" in model_choice_lower
        or QWEN38_27B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN38_27B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.8 27B"
    elif (
        "qwen3.6-35b-a3b" in model_choice_lower
        or QWEN36_35B_A3B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN36_35B_A3B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.6 35B-A3B"
    elif (
        "qwen3.5-122b" in model_choice_lower
        or "qwen-3.5-122b" in model_choice_lower
        or QWEN35_122B_A10B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = QWEN35_122B_A10B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Qwen 3.5 122B-A10B"
    elif (
        "nvidia-nemotron-3-nano-30b-a3b-nvfp4" in model_choice_lower
        or "nvidia-nemotron-3-nano-30b-a3b" in model_choice_lower
        or NVIDIA_NEMOTRON_30B_A3B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = NVIDIA_NEMOTRON_30B_A3B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "NVIDIA Nemotron 3 Nano 30B A3B NVFP4"
    elif (
        "gemma-4-31b-bnb" in model_choice_lower
        or GEMMA4_31B_BNB_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = GEMMA4_31B_BNB_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Gemma 4 31B bnb"
    elif (
        "gemma-4-12b-bnb" in model_choice_lower
        or GEMMA4_12B_BNB_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = GEMMA4_12B_BNB_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Gemma 4 12B bnb"
    elif (
        "muse-glimmer" in model_choice_lower
        or "muse glimmer" in model_choice_lower
        or MUSE_GLIMMER_15_30B_REPO_ID in model_choice_lower
    ):
        LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = MUSE_GLIMMER_15_30B_REPO_ID
        LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE = "Muse Glimmer 1.5 30B"

if (
    SHOW_TRANSFORMERS_LLM_PII_DETECTION_OPTIONS
    and LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE
):
    display_name = LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE
    model_full_names.append(display_name)
    model_short_names.append(display_name)
    model_source.append("Local")

# Set MULTIMODAL_PROMPT_FORMAT based on model choice
if LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE in [
    "Gemma 3 12B",
    "Gemma 3 27B",
    "Ministral 3 14B Instruct",
    "Qwen 3 8B Instruct",
    "Qwen 3.5 0.8B",
    "Qwen 3.5 2B",
    "Qwen 3.5 4B",
    "Qwen 3.5 9B",
    "Qwen 3.5 27B (4-bit)",
    "Qwen 3.5 27B",
    "Qwen 3.5 35B-A3B",
    "Qwen 3.6 27B (4-bit)",
    "Qwen 3.6 27B",
    "Qwen 3.8 27B (4-bit)",
    "Qwen 3.8 27B",
    "Qwen 3.6 35B-A3B",
    "Qwen 4 35B-A3B",
    "Qwen 3.5 122B-A10B",
    "Gemma 4 31B bnb",
    "Gemma 4 12B bnb",
    "Muse Glimmer 1.5 30B",
]:
    MULTIMODAL_PROMPT_FORMAT = True

OVERRIDE_LLM_TRANSFORMERS_REPO_ID = get_or_create_env_var(
    "OVERRIDE_LLM_TRANSFORMERS_REPO_ID", ""
)
if OVERRIDE_LLM_TRANSFORMERS_REPO_ID:
    LOCAL_TRANSFORMERS_LLM_PII_REPO_ID = OVERRIDE_LLM_TRANSFORMERS_REPO_ID

### AWS Bedrock LLM Model Options

amazon_models = [
    "anthropic.claude-3-haiku-20240307-v1:0",
    "anthropic.claude-3-7-sonnet-20250219-v1:0",
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-sonnet-4-6",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-haiku-5-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-opus-5-5",
    "amazon.nova-micro-v1:0",
    "amazon.nova-lite-v1:0",
    "amazon.nova-pro-v1:0",
    "deepseek.v3-v1:0",
    "openai.GPT-OSS 20B-1:0",
    "openai.gpt-oss-120b-1:0",
    "google.gemma-3-12b-it",
    "google.gemma-3-27b-it",
    "mistral.ministral-3-14b-instruct",
]

if SHOW_AWS_BEDROCK_LLM_MODELS:
    model_full_names.extend(amazon_models)
    model_short_names.extend(
        [
            "haiku",
            "sonnet_3_7",
            "sonnet_4_5",
            "sonnet_4_6",
            "anthropic.claude-sonnet-5",
            "anthropic.claude-haiku-5-5",
            "anthropic.claude-sonnet-5-5",
            "anthropic.claude-opus-5-5",
            "nova_micro",
            "nova_lite",
            "nova_pro",
            "deepseek_v3",
            "gpt_oss_20b_aws",
            "gpt_oss_120b_aws",
            "gemma_3_12b_it",
            "gemma_3_27b_it",
            "ministral_3_14b_instruct",
        ]
    )
    model_source.extend(["AWS"] * len(amazon_models))

gemini_models = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-pro-latest",
    "gemini-helium",
    "gemini-hydrogen",
]

if SHOW_GEMINI_LLM_MODELS:
    model_full_names.extend(gemini_models)
    model_short_names.extend(["gemini_flash_lite", "gemini_flash", "gemini_pro"])
    model_source.extend(["Gemini"] * len(gemini_models))

azure_models = ["gpt-5-mini", "gpt-4o-mini"]

# Register Azure/OpenAI AI models (model names must match your Azure/OpenAI deployments)
if SHOW_AZURE_LLM_MODELS:
    # Example deployments; adjust to the deployments you actually create in Azure/OpenAI
    model_full_names.extend(azure_models)
    model_short_names.extend(["gpt-5-mini", "gpt-4o-mini"])
    model_source.extend(["Azure/OpenAI"] * len(azure_models))


# Register inference-server models
CHOSEN_INFERENCE_SERVER_PII_MODEL = ""
inference_server_models = [
    "unnamed-inference-server-model",
    "gpt_oss_20b",
    "gemma_3_12b",
    "ministral_3_14b_it",
]

if SHOW_INFERENCE_SERVER_LLM_MODELS:
    # Example inference-server models; adjust to the models you have available on your server
    model_full_names.extend(inference_server_models)
    model_short_names.extend(inference_server_models)
    model_source.extend(["inference-server"] * len(inference_server_models))

    CHOSEN_INFERENCE_SERVER_PII_MODEL = get_or_create_env_var(
        "CHOSEN_INFERENCE_SERVER_PII_MODEL", inference_server_models[0]
    )

    # If the chosen inference server model is not in the list of inference server models, add it to the list
    if CHOSEN_INFERENCE_SERVER_PII_MODEL not in inference_server_models:
        model_full_names.append(CHOSEN_INFERENCE_SERVER_PII_MODEL)
        model_short_names.append(CHOSEN_INFERENCE_SERVER_PII_MODEL)
        model_source.append("inference-server")

# Inference Server LLM Model Choice for PII Detection
# This is the primary config variable for choosing inference server models for PII detection
# Note: This must be defined after CHOSEN_INFERENCE_SERVER_PII_MODEL
INFERENCE_SERVER_LLM_PII_MODEL_CHOICE = get_or_create_env_var(
    "INFERENCE_SERVER_LLM_PII_MODEL_CHOICE",
    (
        DEFAULT_INFERENCE_SERVER_PII_MODEL
        if DEFAULT_INFERENCE_SERVER_PII_MODEL
        else (
            CHOSEN_INFERENCE_SERVER_PII_MODEL
            if CHOSEN_INFERENCE_SERVER_PII_MODEL
            else ""
        )
    ),
)  # Model choice for inference-server PII detection. Defaults to DEFAULT_INFERENCE_SERVER_PII_MODEL, then CHOSEN_INFERENCE_SERVER_PII_MODEL


def apply_inference_server_pii_model_override(model: str) -> None:
    """Rebind ``INFERENCE_SERVER_LLM_PII_MODEL_CHOICE`` to *model* for this process.

    Same by-value import problem as :func:`apply_inference_server_api_url_override`:
    consumer modules (file_redaction, custom_image_analyser_engine,
    data_anonymise) bound the constant at import time, so rebinding the module
    global plus every loaded consumer makes a per-run model override (e.g.
    cli_redact's ``--inference_server_pii_model``) take effect regardless of
    import order.
    """
    global INFERENCE_SERVER_LLM_PII_MODEL_CHOICE
    model = (model or "").strip()
    if not model:
        return
    INFERENCE_SERVER_LLM_PII_MODEL_CHOICE = model
    os.environ["INFERENCE_SERVER_LLM_PII_MODEL_CHOICE"] = model

    import sys

    tools_dir = Path(__file__).resolve().parent
    for name, module in list(sys.modules.items()):
        if module is None or name == __name__:
            continue
        if not hasattr(module, "INFERENCE_SERVER_LLM_PII_MODEL_CHOICE"):
            continue
        mod_file = getattr(module, "__file__", None)
        in_tools = bool(mod_file) and Path(mod_file).resolve().parent == tools_dir
        if in_tools or name in ("app", "cli_redact", "lambda_entrypoint"):
            try:
                setattr(module, "INFERENCE_SERVER_LLM_PII_MODEL_CHOICE", model)
            except Exception:
                pass


# Is Llama Swap used for model selection?
USE_LLAMA_SWAP = convert_string_to_boolean(
    get_or_create_env_var("USE_LLAMA_SWAP", "False")
)

###
# Map all model names to their short names and sources
###

model_name_map = {
    full: {"short_name": short, "source": source}
    for full, short, source in zip(model_full_names, model_short_names, model_source)
}

if SHOW_TRANSFORMERS_LLM_PII_DETECTION_OPTIONS:
    default_model_choice = LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE
elif SHOW_INFERENCE_SERVER_LLM_MODELS:
    default_model_choice = CHOSEN_INFERENCE_SERVER_PII_MODEL
elif SHOW_AWS_BEDROCK_LLM_MODELS:
    default_model_choice = amazon_models[0]
elif SHOW_GEMINI_LLM_MODELS:
    default_model_choice = gemini_models[0]
elif SHOW_AZURE_LLM_MODELS:
    default_model_choice = azure_models[0]
else:
    default_model_choice = ""

if default_model_choice:
    default_model_source = model_name_map[default_model_choice]["source"]
    model_sources = list(
        set([model_name_map[model]["source"] for model in model_full_names])
    )
else:
    default_model_source = ""
    model_sources = []


def update_model_choice_config(default_model_source, model_name_map):
    # Filter models by source and return the first matching model name
    matching_models = [
        model_name
        for model_name, model_info in model_name_map.items()
        if model_info["source"] == default_model_source
    ]

    output_model = matching_models[0] if matching_models else model_full_names[0]

    return output_model, matching_models


if default_model_source:
    default_model_choice, default_source_models = update_model_choice_config(
        default_model_source, model_name_map
    )
else:
    default_model_choice = ""
    default_source_models = []

DIRECT_MODE_INFERENCE_SERVER_MODEL = get_or_create_env_var(
    "DIRECT_MODE_INFERENCE_SERVER_MODEL",
    CHOSEN_INFERENCE_SERVER_PII_MODEL if CHOSEN_INFERENCE_SERVER_PII_MODEL else "",
)

# Cloud LLM Model Choice for PII Detection (AWS Bedrock)
# Note: This should be set after amazon_models is defined
CLOUD_LLM_PII_MODEL_CHOICE = get_or_create_env_var(
    "CLOUD_LLM_PII_MODEL_CHOICE",
    "amazon.nova-pro-v1:0",  # "anthropic.claude-3-7-sonnet-20250219-v1:0" # "amazon.nova-pro-v1:0",  # "anthropic.claude-3-7-sonnet-20250219-v1:0",  # Default AWS Bedrock model for PII detection
)

# Cloud LLM model used for PII detection when custom_instructions are provided.
# If set and non-empty, overrides CLOUD_LLM_PII_MODEL_CHOICE whenever custom instructions are passed to the LLM (e.g. allow-list style rules). Leave empty to always use CLOUD_LLM_PII_MODEL_CHOICE.
CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE = get_or_create_env_var(
    "CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE",
    "amazon.nova-pro-v1:0",  # Empty = use CLOUD_LLM_PII_MODEL_CHOICE even with custom instructions
)

# Cloud LLM Model Choice for summarisation (AWS Bedrock / cloud)
# Used by tools/summaries.py; separate from CLOUD_LLM_PII_MODEL_CHOICE so a different model can be used for summarisation vs entity detection.
CLOUD_SUMMARISATION_MODEL_CHOICE = get_or_create_env_var(
    "CLOUD_SUMMARISATION_MODEL_CHOICE",
    "amazon.nova-lite-v1:0",  # Default AWS Bedrock model for summarisation
)

# VLM Model Choice for cloud VLM OCR (defaults to first available cloud model)
# Note: This should be set after model lists are defined
CLOUD_VLM_MODEL_CHOICE = get_or_create_env_var(
    "CLOUD_VLM_MODEL_CHOICE",
    "amazon.nova-pro-v1:0",  # In tests I have seen amazon nova pro outperform qwen3-vl-235b-a22b #"qwen.qwen3-vl-235b-a22b",  # Will be set to default below if empty
)  # Default model choice for cloud VLM OCR (Bedrock, Gemini, or Azure/OpenAI)

# Set default CLOUD_VLM_MODEL_CHOICE if not provided
if not CLOUD_VLM_MODEL_CHOICE or not CLOUD_VLM_MODEL_CHOICE.strip():
    # Set default based on available models (priority: AWS Bedrock > Gemini > Azure/OpenAI)
    if SHOW_AWS_BEDROCK_LLM_MODELS and amazon_models:
        CLOUD_VLM_MODEL_CHOICE = amazon_models[0]  # Default to first AWS Bedrock model
    elif SHOW_GEMINI_LLM_MODELS and gemini_models:
        CLOUD_VLM_MODEL_CHOICE = gemini_models[0]  # Default to first Gemini model
    elif SHOW_AZURE_LLM_MODELS and azure_models:
        CLOUD_VLM_MODEL_CHOICE = azure_models[0]  # Default to first Azure/OpenAI model
    else:
        CLOUD_VLM_MODEL_CHOICE = ""  # No default available
else:
    # Use the value from environment variable
    CLOUD_VLM_MODEL_CHOICE = CLOUD_VLM_MODEL_CHOICE.strip()

# Backend used for CUSTOM_VLM_FACES / CUSTOM_VLM_SIGNATURE (face/signature detection).
# One of: 'transformers_vlm', 'inference_vlm', 'bedrock_vlm'.
# Bedrock is only usable when AWS is actually available (RUN_AWS_FUNCTIONS or env keys);
# with neither set, fall back to the local inference server so local runs don't hard-fail.
_AWS_VLM_AVAILABLE = RUN_AWS_FUNCTIONS or bool(AWS_ACCESS_KEY and AWS_SECRET_KEY)
CUSTOM_VLM_BACKEND = (
    get_or_create_env_var("CUSTOM_VLM_BACKEND", "bedrock_vlm").strip().lower()
)
if CUSTOM_VLM_BACKEND not in ("transformers_vlm", "inference_vlm", "bedrock_vlm"):
    CUSTOM_VLM_BACKEND = "bedrock_vlm" if _AWS_VLM_AVAILABLE else "inference_vlm"
if CUSTOM_VLM_BACKEND == "bedrock_vlm" and not _AWS_VLM_AVAILABLE:
    print(
        "CUSTOM_VLM_BACKEND=bedrock_vlm but RUN_AWS_FUNCTIONS=False and no AWS access keys "
        "are set; falling back to 'inference_vlm' for CUSTOM_VLM face/signature detection."
    )
    CUSTOM_VLM_BACKEND = "inference_vlm"

# Minimum confidence for CUSTOM_VLM face/signature detections to be kept.
# Values can be provided either as 0..1 or 0..100. Internally interpreted as 0..1.
CUSTOM_VLM_MIN_CONFIDENCE = float(
    get_or_create_env_var("CUSTOM_VLM_MIN_CONFIDENCE", "0.65")
)
if CUSTOM_VLM_MIN_CONFIDENCE > 1.0:
    CUSTOM_VLM_MIN_CONFIDENCE = CUSTOM_VLM_MIN_CONFIDENCE / 100.0
CUSTOM_VLM_MIN_CONFIDENCE = max(0.0, min(1.0, CUSTOM_VLM_MIN_CONFIDENCE))

# Local transformers LLM generation parameters
LLM_MODEL_DTYPE = get_or_create_env_var("LLM_MODEL_DTYPE", "bfloat16")
QUANTISE_TRANSFORMERS_LLM_MODELS = convert_string_to_boolean(
    get_or_create_env_var("QUANTISE_TRANSFORMERS_LLM_MODELS", "False")
)
INT8_WITH_OFFLOAD_TO_CPU = convert_string_to_boolean(
    get_or_create_env_var("INT8_WITH_OFFLOAD_TO_CPU", "False")
)
COMPILE_MODE = get_or_create_env_var("COMPILE_MODE", "reduce-overhead")
COMPILE_TRANSFORMERS = convert_string_to_boolean(
    get_or_create_env_var("COMPILE_TRANSFORMERS", "False")
)

PRINT_TRANSFORMERS_USER_PROMPT = convert_string_to_boolean(
    get_or_create_env_var("PRINT_TRANSFORMERS_USER_PROMPT", "False")
)

LLM_TEMPERATURE = float(get_or_create_env_var("LLM_TEMPERATURE", "0.1"))
LLM_TOP_K = int(
    get_or_create_env_var("LLM_TOP_K", "64")
)  # https://docs.unsloth.ai/basics/gemma-3-how-to-run-and-fine-tune
LLM_MIN_P = float(get_or_create_env_var("LLM_MIN_P", "0"))
LLM_TOP_P = float(get_or_create_env_var("LLM_TOP_P", "0.95"))
LLM_REPETITION_PENALTY = float(get_or_create_env_var("LLM_REPETITION_PENALTY", "1.0"))
LLM_MAX_NEW_TOKENS = int(get_or_create_env_var("LLM_MAX_NEW_TOKENS", "16384"))
LLM_SEED = int(get_or_create_env_var("LLM_SEED", "42"))
LLM_RESET = convert_string_to_boolean(get_or_create_env_var("LLM_RESET", "False"))
LLM_STREAM = convert_string_to_boolean(get_or_create_env_var("LLM_STREAM", "True"))
LLM_THREADS = int(get_or_create_env_var("LLM_THREADS", "-1"))
LLM_CONTEXT_LENGTH = int(
    get_or_create_env_var("LLM_CONTEXT_LENGTH", "32768")
)  # LLM only: maximum context length for text LLMs (e.g. llama.cpp). Separate from MAX_INPUT_TOKEN_LENGTH (VLM).
LLM_STOP_STRINGS = _get_env_list(get_or_create_env_var("LLM_STOP_STRINGS", ""))
LLM_RETRY_ATTEMPTS = int(get_or_create_env_var("NUMBER_OF_RETRY_ATTEMPTS", "10"))
LLM_TIMEOUT_WAIT = int(get_or_create_env_var("TIMEOUT_WAIT", "5"))

# Additional LLM configuration options (not currently implemented)
SPECULATIVE_DECODING = convert_string_to_boolean(
    get_or_create_env_var("SPECULATIVE_DECODING", "False")
)
ASSISTANT_MODEL = get_or_create_env_var(
    "ASSISTANT_MODEL", ""
)  # Not currently implemented


# If you are using e.g. gpt-oss, you can add a reasoning suffix to set reasoning level, or turn it off in the case of Qwen 3 4B
# Use LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE if available, otherwise check LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE
model_type_for_reasoning = LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE

if LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE == "GPT-OSS 20B":
    REASONING_SUFFIX = get_or_create_env_var("REASONING_SUFFIX", "Reasoning: low")
    # print("Using REASONING_SUFFIX: Reasoning: low")
elif "Qwen 3 " in LOCAL_TRANSFORMERS_LLM_PII_MODEL_CHOICE:
    # print("Using REASONING_SUFFIX: /nothink")
    REASONING_SUFFIX = get_or_create_env_var("REASONING_SUFFIX", "/think")
else:
    # print("No reasoning suffix applied")
    REASONING_SUFFIX = get_or_create_env_var("REASONING_SUFFIX", "")

###
# Entities for redaction
###
CHOSEN_COMPREHEND_ENTITIES = get_or_create_env_var(
    "CHOSEN_COMPREHEND_ENTITIES",
    "['EMAIL','ADDRESS','NAME','PHONE', 'PASSPORT_NUMBER', 'UK_NATIONAL_INSURANCE_NUMBER', 'UK_NATIONAL_HEALTH_SERVICE_NUMBER', 'CUSTOM']",
)

FULL_COMPREHEND_ENTITY_LIST = get_or_create_env_var(
    "FULL_COMPREHEND_ENTITY_LIST",
    "['BANK_ACCOUNT_NUMBER','BANK_ROUTING','CREDIT_DEBIT_NUMBER','CREDIT_DEBIT_CVV','CREDIT_DEBIT_EXPIRY','PIN','EMAIL','ADDRESS','NAME','PHONE','SSN','DATE_TIME','PASSPORT_NUMBER','DRIVER_ID','URL','AGE','USERNAME','PASSWORD','AWS_ACCESS_KEY','AWS_SECRET_KEY','IP_ADDRESS','MAC_ADDRESS','LICENSE_PLATE','VEHICLE_IDENTIFICATION_NUMBER','UK_NATIONAL_INSURANCE_NUMBER','INTERNATIONAL_BANK_ACCOUNT_NUMBER','SWIFT_CODE','UK_NATIONAL_HEALTH_SERVICE_NUMBER', 'ALL', 'CUSTOM', 'CUSTOM_FUZZY']",
)

FULL_LLM_ENTITY_LIST = get_or_create_env_var(
    "FULL_LLM_ENTITY_LIST",
    "['EMAIL_ADDRESS', 'STREET_ADDRESS','PERSON_NAME','PHONE_NUMBER', 'DATE_TIME', 'URL', 'IP_ADDRESS', 'AGE', 'BANK_ACCOUNT_NUMBER', 'PASSPORT_NUMBER', 'CUSTOM', 'CUSTOM_FUZZY']",
)

# Entities for LLM-based PII redaction option
CHOSEN_LLM_ENTITIES = get_or_create_env_var(
    "CHOSEN_LLM_ENTITIES",
    "['EMAIL_ADDRESS','STREET_ADDRESS','PERSON_NAME','PHONE_NUMBER', 'CUSTOM']",
)


# Entities for local PII redaction option
CHOSEN_REDACT_ENTITIES = get_or_create_env_var(
    "CHOSEN_REDACT_ENTITIES",
    "['TITLES', 'PERSON', 'PHONE_NUMBER', 'EMAIL_ADDRESS', 'STREETNAME', 'UKPOSTCODE', 'CUSTOM']",
)

FULL_ENTITY_LIST = get_or_create_env_var(
    "FULL_ENTITY_LIST",
    "['TITLES', 'PERSON', 'PHONE_NUMBER', 'EMAIL_ADDRESS', 'STREETNAME', 'UKPOSTCODE', 'CREDIT_CARD', 'CRYPTO', 'DATE_TIME', 'IBAN_CODE', 'IP_ADDRESS', 'NRP', 'LOCATION', 'MEDICAL_LICENSE', 'URL', 'UK_NHS', 'CUSTOM', 'CUSTOM_FUZZY']",
)

# Entity list for the GLiNER PII method, based on the AWS Comprehend entity list
# (more literally descriptive names) plus the deterministic regex/rule entities
# that are routed to spaCy anyway (GLINER_DETERMINISTIC_ENTITIES).
FULL_GLINER_ENTITY_LIST = get_or_create_env_var(
    "FULL_GLINER_ENTITY_LIST",
    "['BANK_ACCOUNT_NUMBER','BANK_ROUTING','CREDIT_DEBIT_NUMBER','CREDIT_DEBIT_CVV','CREDIT_DEBIT_EXPIRY','PIN','EMAIL','ADDRESS','NAME','PHONE','SSN','DATE_TIME','PASSPORT_NUMBER','DRIVER_ID','URL','AGE','USERNAME','PASSWORD','AWS_ACCESS_KEY','AWS_SECRET_KEY','IP_ADDRESS','MAC_ADDRESS','LICENSE_PLATE','VEHICLE_IDENTIFICATION_NUMBER','UK_NATIONAL_INSURANCE_NUMBER','INTERNATIONAL_BANK_ACCOUNT_NUMBER','SWIFT_CODE','UK_NATIONAL_HEALTH_SERVICE_NUMBER','TITLES','STREETNAME','UKPOSTCODE','CUSTOM','CUSTOM_FUZZY']",
)

CHOSEN_GLINER_ENTITIES = get_or_create_env_var(
    "CHOSEN_GLINER_ENTITIES",
    "['EMAIL','ADDRESS','NAME','PHONE', 'PASSPORT_NUMBER', 'UK_NATIONAL_INSURANCE_NUMBER', 'UK_NATIONAL_HEALTH_SERVICE_NUMBER', 'CUSTOM']",
)

# Mapping from entity names (Comprehend-style names, plus Presidio-style aliases from
# FULL_ENTITY_LIST) to GLiNER labels. Labels use the exact snake_case spellings from
# the nvidia/nemotron-pii training dataset (55+ categories) so the zero-shot NER engine
# matches its fine-tuning vocabulary. JSON object of entity name -> list of labels.
GLINER_LABEL_MAP = get_or_create_env_var(
    "GLINER_LABEL_MAP",
    '{"NAME": ["first_name", "last_name"], "EMAIL": ["email"], "PHONE": ["phone_number"], "ADDRESS": ["street_address"], "DATE_TIME": ["date", "date_of_birth", "date_time"], "SSN": ["ssn"], "PASSPORT_NUMBER": ["national_id"], "DRIVER_ID": ["certificate_license_number"], "URL": ["url"], "AGE": ["age"], "USERNAME": ["user_name"], "PASSWORD": ["password"], "IP_ADDRESS": ["ipv4", "ipv6"], "MAC_ADDRESS": ["mac_address"], "BANK_ACCOUNT_NUMBER": ["account_number"], "INTERNATIONAL_BANK_ACCOUNT_NUMBER": ["account_number", "swift_bic"], "SWIFT_CODE": ["swift_bic"], "BANK_ROUTING": ["bank_routing_number"], "CREDIT_DEBIT_NUMBER": ["credit_debit_card"], "CREDIT_DEBIT_CVV": ["cvv"], "CREDIT_DEBIT_EXPIRY": ["date"], "PIN": ["pin"], "LICENSE_PLATE": ["license_plate"], "VEHICLE_IDENTIFICATION_NUMBER": ["vehicle_identifier"], "AWS_ACCESS_KEY": ["api_key"], "AWS_SECRET_KEY": ["api_key", "password"], "UK_NATIONAL_INSURANCE_NUMBER": ["national_id"], "UK_NATIONAL_HEALTH_SERVICE_NUMBER": ["medical_record_number", "health_plan_beneficiary_number"], "TITLES": ["occupation"], "STREETNAME": ["street_address"], "UKPOSTCODE": ["postcode"], "CUSTOM": ["unique_id"], "CUSTOM_FUZZY": ["unique_id"], "PERSON": ["first_name", "last_name"], "EMAIL_ADDRESS": ["email"], "PHONE_NUMBER": ["phone_number"], "CREDIT_CARD": ["credit_debit_card"], "CRYPTO": ["account_number"], "IBAN_CODE": ["account_number", "swift_bic"], "NRP": ["national_id"], "LOCATION": ["city", "state", "country", "county"], "MEDICAL_LICENSE": ["medical_record_number", "certificate_license_number"], "UK_NHS": ["medical_record_number", "health_plan_beneficiary_number"]}',
)


CUSTOM_ENTITIES = get_or_create_env_var(
    "CUSTOM_ENTITIES",
    "['TITLES', 'UKPOSTCODE', 'STREETNAME']",
)


DEFAULT_HANDWRITE_SIGNATURE_CHECKBOX = get_or_create_env_var(
    "DEFAULT_HANDWRITE_SIGNATURE_CHECKBOX", "[]"
)

HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS = get_or_create_env_var(
    "HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS",
    "['Extract handwriting', 'Extract signatures']",
)

if HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS:
    HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS = _get_env_list(
        HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS
    )

INCLUDE_FORM_EXTRACTION_TEXTRACT_OPTION = get_or_create_env_var(
    "INCLUDE_FORM_EXTRACTION_TEXTRACT_OPTION", "False"
)
INCLUDE_LAYOUT_EXTRACTION_TEXTRACT_OPTION = get_or_create_env_var(
    "INCLUDE_LAYOUT_EXTRACTION_TEXTRACT_OPTION", "False"
)
INCLUDE_TABLE_EXTRACTION_TEXTRACT_OPTION = get_or_create_env_var(
    "INCLUDE_TABLE_EXTRACTION_TEXTRACT_OPTION", "False"
)
INCLUDE_FACE_IDENTIFICATION_TEXTRACT_OPTION = get_or_create_env_var(
    "INCLUDE_FACE_IDENTIFICATION_TEXTRACT_OPTION", "False"
)

if INCLUDE_FORM_EXTRACTION_TEXTRACT_OPTION == "True":
    HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS.append("Extract forms")
if INCLUDE_LAYOUT_EXTRACTION_TEXTRACT_OPTION == "True":
    HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS.append("Extract layout")
if INCLUDE_TABLE_EXTRACTION_TEXTRACT_OPTION == "True":
    HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS.append("Extract tables")
if INCLUDE_FACE_IDENTIFICATION_TEXTRACT_OPTION == "True":
    HANDWRITE_SIGNATURE_TEXTBOX_FULL_OPTIONS.append("Face detection")

# Whether to split punctuation from words in Textract output
# If True, punctuation marks (full stops, commas, quotes, brackets, etc.) will be separated
# from alphanumeric characters and returned as separate words with separate bounding boxes.
# If False, words will be returned as-is from Textract (original behavior).
SPLIT_PUNCTUATION_FROM_WORDS = convert_string_to_boolean(
    get_or_create_env_var("SPLIT_PUNCTUATION_FROM_WORDS", "True")
)

DEFAULT_SEARCH_QUERY = get_or_create_env_var("DEFAULT_SEARCH_QUERY", "")
DEFAULT_FUZZY_SPELLING_MISTAKES_NUM = int(
    get_or_create_env_var("DEFAULT_FUZZY_SPELLING_MISTAKES_NUM", "0")
)

DEFAULT_PAGE_MIN = int(get_or_create_env_var("DEFAULT_PAGE_MIN", "0"))

DEFAULT_PAGE_MAX = int(get_or_create_env_var("DEFAULT_PAGE_MAX", "0"))


### Language selection options

SHOW_LANGUAGE_SELECTION = convert_string_to_boolean(
    get_or_create_env_var("SHOW_LANGUAGE_SELECTION", "False")
)

DEFAULT_LANGUAGE_FULL_NAME = get_or_create_env_var(
    "DEFAULT_LANGUAGE_FULL_NAME", "english"
)
DEFAULT_LANGUAGE = get_or_create_env_var(
    "DEFAULT_LANGUAGE", "en"
)  # For tesseract, ensure the Tesseract language data (e.g., fra.traineddata) is installed on your system. You can find the relevant language packs here: https://github.com/tesseract-ocr/tessdata.
# For paddle, ensure the paddle language data (e.g., fra.traineddata) is installed on your system. You can find information on supported languages here: https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html
# For AWS Comprehend, only English and Spanish are supported https://docs.aws.amazon.com/comprehend/latest/dg/how-pii.html ['en', 'es']
# AWS Textract automatically detects the language of the document and supports the following languages: https://aws.amazon.com/textract/faqs/#topic-0. 'English, Spanish, Italian, Portuguese, French, German. Handwriting, Invoices and Receipts, Identity documents and Queries processing are in English only'

textract_language_choices = get_or_create_env_var(
    "textract_language_choices", "['en', 'es', 'fr', 'de', 'it', 'pt']"
)
aws_comprehend_language_choices = get_or_create_env_var(
    "aws_comprehend_language_choices", "['en', 'es']"
)

# The choices that the user sees
MAPPED_LANGUAGE_CHOICES = get_or_create_env_var(
    "MAPPED_LANGUAGE_CHOICES",
    "['english', 'french', 'german', 'spanish', 'italian', 'dutch', 'portuguese', 'chinese', 'japanese', 'korean', 'lithuanian', 'macedonian', 'norwegian_bokmaal', 'polish', 'romanian', 'russian', 'slovenian', 'swedish', 'catalan', 'ukrainian']",
)
LANGUAGE_CHOICES = get_or_create_env_var(
    "LANGUAGE_CHOICES",
    "['en', 'fr', 'de', 'es', 'it', 'nl', 'pt', 'zh', 'ja', 'ko', 'lt', 'mk', 'nb', 'pl', 'ro', 'ru', 'sl', 'sv', 'ca', 'uk']",
)

###
# Duplicate detection settings
###
DEFAULT_DUPLICATE_DETECTION_THRESHOLD = float(
    get_or_create_env_var("DEFAULT_DUPLICATE_DETECTION_THRESHOLD", "0.95")
)
DEFAULT_MIN_CONSECUTIVE_PAGES = int(
    get_or_create_env_var("DEFAULT_MIN_CONSECUTIVE_PAGES", "1")
)
USE_GREEDY_DUPLICATE_DETECTION = convert_string_to_boolean(
    get_or_create_env_var("USE_GREEDY_DUPLICATE_DETECTION", "True")
)
DEFAULT_COMBINE_PAGES = convert_string_to_boolean(
    get_or_create_env_var("DEFAULT_COMBINE_PAGES", "True")
)  # Combine text from the same page number within a file. Alternative will enable line-level duplicate detection.
DEFAULT_MIN_WORD_COUNT = int(get_or_create_env_var("DEFAULT_MIN_WORD_COUNT", "10"))
REMOVE_DUPLICATE_ROWS = convert_string_to_boolean(
    get_or_create_env_var("REMOVE_DUPLICATE_ROWS", "False")
)


###
# File output options
###
# Should the output pdf redaction boxes be drawn using the custom box colour?
USE_GUI_BOX_COLOURS_FOR_OUTPUTS = convert_string_to_boolean(
    get_or_create_env_var("USE_GUI_BOX_COLOURS_FOR_OUTPUTS", "False")
)

# This is the colour of the output pdf redaction boxes. Should be a tuple of three integers between 0 and 255
CUSTOM_BOX_COLOUR = get_or_create_env_var("CUSTOM_BOX_COLOUR", "(0, 0, 0)")

if CUSTOM_BOX_COLOUR == "grey":
    # only "grey" is currently supported as a custom box colour by name, or a tuple of three integers between 0 and 255
    CUSTOM_BOX_COLOUR = (128, 128, 128)
else:
    try:
        components_str = CUSTOM_BOX_COLOUR.strip("()").split(",")
        CUSTOM_BOX_COLOUR = tuple(
            int(c.strip()) for c in components_str
        )  # Always gives a tuple of three integers between 0 and 255
    except Exception as e:
        print(f"Error initialising CUSTOM_BOX_COLOUR: {e}, returning default black")
        CUSTOM_BOX_COLOUR = (
            0,
            0,
            0,
        )  # Default to black if the custom box colour is not a valid tuple of three integers between 0 and 255

# Apply redactions defaults to images, graphics, and text, from: https://pymupdf.readthedocs.io/en/latest/page.html#Page.apply_redactions
# For images, the default is set to 0, to ignore. Text presented in images is effectively removed by the overlapping rectangle shape that becomes an embedded part of the document (see the redact_single_box function in file_redaction.py).
APPLY_REDACTIONS_IMAGES = int(
    get_or_create_env_var("APPLY_REDACTIONS_IMAGES", "0")
)  # The default (2) blanks out overlapping pixels. PDF_REDACT_IMAGE_NONE | 0 ignores, and PDF_REDACT_IMAGE_REMOVE | 1 completely removes images overlapping any redaction annotation. Option PDF_REDACT_IMAGE_REMOVE_UNLESS_INVISIBLE | 3 only removes images that are actually visible.
APPLY_REDACTIONS_GRAPHICS = int(
    get_or_create_env_var("APPLY_REDACTIONS_GRAPHICS", "0")
)  # How to redact overlapping vector graphics (also called "line-art" or "drawings"). (2) removes any overlapping vector graphics. PDF_REDACT_LINE_ART_NONE | 0 ignores, and PDF_REDACT_LINE_ART_REMOVE_IF_COVERED | 1 removes graphics fully contained in a redaction annotation.
APPLY_REDACTIONS_TEXT = int(
    get_or_create_env_var("APPLY_REDACTIONS_TEXT", "0")
)  # The default PDF_REDACT_TEXT_REMOVE | 0 removes all characters whose boundary box overlaps any redaction rectangle. This complies with the original legal / data protection intentions of redaction annotations. Other use cases however may require to keep text while redacting vector graphics or images. This can be achieved by setting text=True|PDF_REDACT_TEXT_NONE | 1. This does not comply with the data protection intentions of redaction annotations. Do so at your own risk.

# If you don't want to redact the text, but instead just draw a box over it, set this to True
RETURN_PDF_FOR_REVIEW = convert_string_to_boolean(
    get_or_create_env_var("RETURN_PDF_FOR_REVIEW", "True")
)

# When True (and RETURN_PDF_FOR_REVIEW), write _redacted.pdf then _redactions_for_review.pdf
# using two sequential full-document passes instead of two simultaneous PyMuPDF Document
# objects. Cuts peak RAM (~halves PDF working set); roughly doubles apply time for those outputs.
TWO_PASS_REVIEW_PDF_LOW_MEMORY = convert_string_to_boolean(
    get_or_create_env_var("TWO_PASS_REVIEW_PDF_LOW_MEMORY", "False")
)

RETURN_REDACTED_PDF = convert_string_to_boolean(
    get_or_create_env_var("RETURN_REDACTED_PDF", "True")
)  # Return a redacted PDF at the end of the redaction task. Could be useful to set this to "False" if you want to ensure that the user always goes to the 'Review Redactions' tab before getting the final redacted PDF product.

# Optional Pass 1 sanity QA after initial redaction (coverage report + optional sibling pruned CSV).
# Does not auto-apply review edits or run VLM — see tools/post_redaction_pass1_qa.py.
POST_REDACT_PASS1_QA = convert_string_to_boolean(
    get_or_create_env_var("POST_REDACT_PASS1_QA", "False")
)
POST_REDACT_PASS1_AUTO_PRUNE = convert_string_to_boolean(
    get_or_create_env_var("POST_REDACT_PASS1_AUTO_PRUNE", "False")
)
POST_REDACT_PASS1_USE_DENY_ALLOW_LISTS = convert_string_to_boolean(
    get_or_create_env_var("POST_REDACT_PASS1_USE_DENY_ALLOW_LISTS", "True")
)
POST_REDACT_PASS1_MUST_REDACT_PATH = get_or_create_env_var(
    "POST_REDACT_PASS1_MUST_REDACT_PATH", ""
)
POST_REDACT_PASS1_MUST_NOT_REDACT_PATH = get_or_create_env_var(
    "POST_REDACT_PASS1_MUST_NOT_REDACT_PATH", ""
)
POST_REDACT_PASS1_MIN_WORD_LENGTH = int(
    get_or_create_env_var("POST_REDACT_PASS1_MIN_WORD_LENGTH", "3")
)
POST_REDACT_PASS1_INCLUDE_IN_OUTPUTS = convert_string_to_boolean(
    get_or_create_env_var("POST_REDACT_PASS1_INCLUDE_IN_OUTPUTS", "True")
)

###
# AgentCore Harness (agentic redaction inside the main app, see tools/agentcore_harness.py)
###

# Show the "AI agent redaction instructions" box on the Redact PDFs/images tab and route
# instruction-driven runs to a Bedrock AgentCore Harness (redaction tools run in this container).
USE_AGENTCORE = convert_string_to_boolean(
    get_or_create_env_var("USE_AGENTCORE", "False")
)
AGENTCORE_HARNESS_ARN = get_or_create_env_var("AGENTCORE_HARNESS_ARN", "")
AGENTCORE_HARNESS_ENDPOINT = get_or_create_env_var(
    "AGENTCORE_HARNESS_ENDPOINT", "DEFAULT"
)
AGENTCORE_REGION = get_or_create_env_var("AGENTCORE_REGION", AWS_REGION)
# s3://bucket/prefix/ used to exchange page-review bundles with harness subagents.
AGENTCORE_HARNESS_S3_STAGING_PREFIX = get_or_create_env_var(
    "AGENTCORE_HARNESS_S3_STAGING_PREFIX",
    f"s3://{S3_OUTPUTS_BUCKET}/harness-staging/" if S3_OUTPUTS_BUCKET else "",
)
AGENTCORE_HARNESS_MAX_TOOL_ROUNDS = int(
    get_or_create_env_var("AGENTCORE_HARNESS_MAX_TOOL_ROUNDS", "60")
)
AGENTCORE_HARNESS_ENABLE_PAGE_REVIEW = convert_string_to_boolean(
    get_or_create_env_var("AGENTCORE_HARNESS_ENABLE_PAGE_REVIEW", "True")
)
AGENTCORE_HARNESS_PRESIGN_SECONDS = int(
    get_or_create_env_var("AGENTCORE_HARNESS_PRESIGN_SECONDS", "3600")
)
# Max characters returned to the harness by read_session_text in one call.
AGENTCORE_HARNESS_MAX_READ_CHARS = int(
    get_or_create_env_var("AGENTCORE_HARNESS_MAX_READ_CHARS", "60000")
)
AGENTCORE_HARNESS_MODEL_ID = get_or_create_env_var(
    "AGENTCORE_HARNESS_MODEL_ID", ""
)  # Logged as llm_model_name on harness usage rows (task=agent)

# When True, Gradio "Redact with AI agent" runs in a background thread so a browser
# refresh does not cancel the InvokeHarness loop. Default False keeps today's
# streaming generator (cancel-on-disconnect).
AGENTCORE_HARNESS_DETACHED_JOBS = convert_string_to_boolean(
    get_or_create_env_var("AGENTCORE_HARNESS_DETACHED_JOBS", "False")
)

AGENT_REDACTION_ACCORDION_OPEN = convert_string_to_boolean(
    get_or_create_env_var("AGENT_REDACTION_ACCORDION_OPEN", "True")
)  # Agentcore instructions accordion open by default

# Main Gradio app gold eval (reuse app_evals gold cases + CSV).
APP_EVAL_ENABLED = convert_string_to_boolean(
    get_or_create_env_var("APP_EVAL_ENABLED", "False")
)
APP_EVAL_AUTO_GOLD = convert_string_to_boolean(
    get_or_create_env_var("APP_EVAL_AUTO_GOLD", "True")
)

COMPRESS_REDACTED_PDF = convert_string_to_boolean(
    get_or_create_env_var("COMPRESS_REDACTED_PDF", "False")
)  # On low memory systems, the compression options in pymupdf can cause the app to crash if the PDF is longer than 500 pages or so. Setting this to False will save the PDF only with a basic cleaning option enabled

# When True, print lightweight timing for apply_redactions_to_review_df_and_files (page_sizes build, per-page redaction, review CSV). For debugging hotspots only.
PROFILE_REDACTION_APPLY = convert_string_to_boolean(
    get_or_create_env_var("PROFILE_REDACTION_APPLY", "False")
)

# When True, merge overlapping or very close redaction boxes into fewer larger rectangles before applying (reduces redact_single_box calls on dense pages). Off by default. Warning - may turn a page into one single large redaction box if there are many redactions on the page.
MERGE_SMALL_REDACTIONS = convert_string_to_boolean(
    get_or_create_env_var("MERGE_SMALL_REDACTIONS", "False")
)

# When True (and MERGE_SMALL_REDACTIONS), only merge boxes that are on the same visual text line.
# Implemented as a required minimum vertical overlap ratio between the two boxes.
#
# This prevents pathological merges where two separate redactions on different lines get unioned into
# one huge rectangle (e.g., if the merge threshold is large relative to the coordinate scale).
MERGE_SMALL_REDACTIONS_SAME_LINE_ONLY = convert_string_to_boolean(
    get_or_create_env_var("MERGE_SMALL_REDACTIONS_SAME_LINE_ONLY", "True")
)

# Minimum vertical overlap ratio (0–1) required for two boxes to be considered "same line" for merging.
# Ratio is computed as overlap_height / min(height1, height2).
try:
    _merge_small_redactions_min_y_overlap_ratio = float(
        get_or_create_env_var(
            "MERGE_SMALL_REDACTIONS_MIN_Y_OVERLAP_RATIO", "0.6"
        ).strip()
        or "0.6"
    )
except ValueError:
    _merge_small_redactions_min_y_overlap_ratio = 0.6
MERGE_SMALL_REDACTIONS_MIN_Y_OVERLAP_RATIO = max(
    0.0, min(1.0, _merge_small_redactions_min_y_overlap_ratio)
)

# Height of the PyMuPDF text-removal strip (add_redact_annot) as a fraction of the redaction
# bbox height, centered vertically. Lower values reduce adjacent-line text removal in tight
# layouts; too low may leave selectable text. Ignored for whole-page / very tall boxes.
try:
    _redact_text_strip_height_fraction = float(
        get_or_create_env_var("REDACT_TEXT_STRIP_HEIGHT_FRACTION", "0.6").strip()
        or "0.6"
    )
except ValueError:
    _redact_text_strip_height_fraction = 0.6
REDACT_TEXT_STRIP_HEIGHT_FRACTION = max(
    1e-6, min(1.0, _redact_text_strip_height_fraction)
)

# When True, use Polars for review DataFrame coordinate scaling and CSV write in apply_redactions_to_review_df_and_files (faster for large annotation sets).
USE_POLARS_FOR_REVIEW = convert_string_to_boolean(
    get_or_create_env_var("USE_POLARS_FOR_REVIEW", "True")
)

# Review overlay PNG export: draw the first N characters of each redaction label on the image (0 = disabled).
try:
    _review_abbrev_n = int(
        get_or_create_env_var("REVIEW_OVERLAY_LABEL_ABBREV_CHARS", "0").strip() or "0"
    )
except ValueError:
    _review_abbrev_n = 0
REVIEW_OVERLAY_LABEL_ABBREV_CHARS = max(0, min(24, _review_abbrev_n))

# Review overlay abbreviation font: 0 = automatic from image width (max(9, min(16, w//90))); else fixed pixel size (clamped 6–96).
try:
    _review_overlay_label_font = int(
        get_or_create_env_var("REVIEW_OVERLAY_LABEL_FONT_PX", "0").strip() or "0"
    )
except ValueError:
    _review_overlay_label_font = 0
REVIEW_OVERLAY_LABEL_FONT_PX = max(0, min(96, _review_overlay_label_font))

# Review overlay export: if width*height exceeds this, scale down (preserving aspect) before saving. 0 = no limit.
try:
    _review_overlay_max_px = int(
        get_or_create_env_var("REVIEW_OVERLAY_MAX_PIXELS", "4000000").strip() or "0"
    )
except ValueError:
    _review_overlay_max_px = 4_000_000
REVIEW_OVERLAY_MAX_PIXELS = max(0, _review_overlay_max_px)

# Target maximum file size for review overlay JPEG output (default 500 KiB, same order as OCR page visualisations).
try:
    _review_overlay_max_bytes = int(
        get_or_create_env_var("REVIEW_OVERLAY_MAX_FILE_BYTES", str(500 * 1024)).strip()
        or str(500 * 1024)
    )
except ValueError:
    _review_overlay_max_bytes = 500 * 1024
REVIEW_OVERLAY_MAX_FILE_BYTES = max(
    50_000, min(20 * 1024 * 1024, _review_overlay_max_bytes)
)

# Review-tab image annotator viewport cap (CSS length, e.g. 75vh or 900px). Large page
# PNGs at 300 DPI can exceed 8000px tall; without a cap the tab grows and hides controls
# below the canvas (especially in Hugging Face Space iframes).
REVIEW_ANNOTATOR_MAX_HEIGHT = (
    get_or_create_env_var("REVIEW_ANNOTATOR_MAX_HEIGHT", "75vh").strip() or "75vh"
)

# When True and multiple file paths are given, process each file in parallel in apply_redactions_to_review_df_and_files. Off by default.
ENABLE_PARALLEL_FILES_APPLY_REDACTIONS = convert_string_to_boolean(
    get_or_create_env_var("ENABLE_PARALLEL_FILES_APPLY_REDACTIONS", "True")
)

# When True, build review DataFrame from all_image_annotations in chunked parallel workers (experimental). Off by default.
ENABLE_REVIEW_CSV_PARALLELISM = convert_string_to_boolean(
    get_or_create_env_var("ENABLE_REVIEW_CSV_PARALLELISM", "True")
)

# Batch limits for AWS Comprehend and LLM entity detection. Batches are cut at the nearest
# phrase-ending punctuation (PHRASE_ENDING_PUNCTUATION), newline, or end of page so text
# is never cut mid-sentence.
DEFAULT_NEW_BATCH_CHAR_COUNT = int(
    get_or_create_env_var("DEFAULT_NEW_BATCH_CHAR_COUNT", "2500")
)
DEFAULT_NEW_BATCH_WORD_COUNT = int(DEFAULT_NEW_BATCH_CHAR_COUNT / 5)

###
# APP RUN / GUI OPTIONS
###
# Link to user guide - ensure it is a valid URL
USER_GUIDE_URL = validate_safe_url(
    get_or_create_env_var(
        "USER_GUIDE_URL", "https://seanpedrick-case.github.io/doc_redaction"
    )
)

DEFAULT_INTRO_TEXT = f"""# Document redaction

Redact personally identifiable information (PII) from documents (PDF, PNG, JPG), Word files (DOCX), or tabular data (XLSX/CSV/Parquet). Please see the [User Guide]({USER_GUIDE_URL}) for a full walkthrough of all the features and settings.
    
To start, upload a document below (or click on an example), then click 'Extract text and redact document' to redact the document. Then, view and modify suggested redactions on the 'Review redactions' tab.

NOTE: The app is not 100% accurate, and it will miss some personal information. It is essential that all outputs are reviewed **by a human** before using the final outputs."""


def _load_intro_text(
    env_var_name: str,
    default_text: str,
    *,
    format_kwargs: dict | None = None,
) -> str:
    """Load intro markdown from env or a ``.txt`` file (same rules as ``INTRO_TEXT``)."""
    format_kwargs = format_kwargs or {}
    text = get_or_create_env_var(env_var_name, default_text)
    if text.endswith(".txt"):
        if validate_path_safety(text, base_path="."):
            try:
                text = secure_file_read(".", text, encoding="utf-8")
                text = text.format(**format_kwargs)
            except FileNotFoundError:
                print(f"Warning: Intro text file not found for {env_var_name}: {text}")
                text = default_text
            except Exception as e:
                print(f"Error reading intro text file for {env_var_name}: {e}")
                text = default_text
        else:
            print(f"Warning: Unsafe file path detected for {env_var_name}: {text}")
            text = default_text
    text = sanitize_markdown_text(text.strip('"').strip("'"))
    if not text or not text.strip():
        print(
            f"Warning: {env_var_name} is empty after sanitisation, using default intro text"
        )
        text = sanitize_markdown_text(default_text)
    return text


INTRO_TEXT = _load_intro_text(
    "INTRO_TEXT",
    DEFAULT_INTRO_TEXT,
    format_kwargs={"USER_GUIDE_URL": USER_GUIDE_URL},
)


# App fills screen width or not
FILL_SCREEN_WIDTH = convert_string_to_boolean(
    get_or_create_env_var("FILL_SCREEN_WIDTH", "False")
)

# Get some environment variables and Launch the Gradio app
COGNITO_AUTH = convert_string_to_boolean(get_or_create_env_var("COGNITO_AUTH", "False"))

_LOGOUT_BUTTON_URL_RAW = get_or_create_env_var("LOGOUT_BUTTON_URL", "").strip()
_LOGOUT_BUTTON_ALLOWED_DOMAINS = [
    "seanpedrick-case.github.io",
    "github.io",
    "github.com",
    "sharepoint.com",
    "amazoncognito.com",
]
LOGOUT_BUTTON_URL = (
    validate_safe_url(
        _LOGOUT_BUTTON_URL_RAW,
        allowed_domains=_LOGOUT_BUTTON_ALLOWED_DOMAINS,
        fallback="",
    )
    if _LOGOUT_BUTTON_URL_RAW
    else ""
)
SHOW_LOGOUT_BUTTON = convert_string_to_boolean(
    get_or_create_env_var("SHOW_LOGOUT_BUTTON", "False")
)
LOGOUT_BUTTON_LABEL = get_or_create_env_var("LOGOUT_BUTTON_LABEL", "Log out")
LOGOUT_FOOTER_CSS = """
.logout-footer-row {
    margin-top: 1.5rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--border-color-primary, #e5e5e5);
    justify-content: flex-end !important;
}
"""

###
# SESSION SECURITY (concurrent login detection, active session management, anomaly detection)
###
# Pen-test remediation: detect/respond to multiple concurrent logins from the same account,
# let users view and terminate their own active sessions with a logbook, and flag mid-session
# IP/User-Agent drift. Everything below defaults to off/inert until SESSION_SECURITY_ENABLED=True.

# Master switch. When False, none of the session-security hooks or UI are added to the app.
SESSION_SECURITY_ENABLED = convert_string_to_boolean(
    get_or_create_env_var("SESSION_SECURITY_ENABLED", "False")
)

# What to do when a second concurrent login for the same resolved username is detected:
# "notify" (tell the older session a new sign-in happened), "invalidate" (end the older
# session at the app layer + best-effort at the IdP), or "both".
SESSION_SECURITY_MODE = get_or_create_env_var("SESSION_SECURITY_MODE", "notify")

# Which client properties to bind a session to and watch for mid-session drift.
SESSION_SECURITY_BIND_IP = convert_string_to_boolean(
    get_or_create_env_var("SESSION_SECURITY_BIND_IP", "True")
)
SESSION_SECURITY_BIND_USER_AGENT = convert_string_to_boolean(
    get_or_create_env_var("SESSION_SECURITY_BIND_USER_AGENT", "True")
)

# What to do when a bound property changes mid-session: "log_only", "notify", or "terminate".
SESSION_SECURITY_ANOMALY_ACTION = get_or_create_env_var(
    "SESSION_SECURITY_ANOMALY_ACTION", "notify"
)

# Client-side heartbeat poll interval (seconds) used for idle tracking and to surface
# notifications/terminations to a tab that is not otherwise triggering new requests.
SESSION_SECURITY_HEARTBEAT_SECONDS = int(
    get_or_create_env_var("SESSION_SECURITY_HEARTBEAT_SECONDS", "120")
)

# Review-tab annotator: merge live canvas box edits into session state (no CSV/PDF write).
REVIEW_ANNOTATOR_AUTO_PERSIST_ENABLED = convert_string_to_boolean(
    get_or_create_env_var("REVIEW_ANNOTATOR_AUTO_PERSIST_ENABLED", "False")
)
REVIEW_ANNOTATOR_AUTO_PERSIST_SECONDS = int(
    get_or_create_env_var("REVIEW_ANNOTATOR_AUTO_PERSIST_SECONDS", "20")
)

# Optional idle timeout (minutes) after which an inactive session is auto-terminated.
# 0 disables idle-timeout enforcement.
SESSION_SECURITY_IDLE_TIMEOUT_MINUTES = int(
    get_or_create_env_var("SESSION_SECURITY_IDLE_TIMEOUT_MINUTES", "0")
)

# Storage backend for the session registry. "memory" is per-process only (fine for a single
# instance/task); "dynamodb" shares session state across multiple replicas/tasks.
SESSION_SECURITY_STORE_BACKEND = get_or_create_env_var(
    "SESSION_SECURITY_STORE_BACKEND", "memory"
)
SESSION_SECURITY_DYNAMODB_TABLE_NAME = get_or_create_env_var(
    "SESSION_SECURITY_DYNAMODB_TABLE_NAME", "redaction_session_security"
)

# Account activity logbook (login/notify/invalidate/anomaly/manual-terminate events).
# Defaults to the same CSV file and DynamoDB table as the existing access log, using the
# unified ACCESS_LOG_UNIFIED_HEADERS schema (distinguish rows via the "event" column).
SESSION_SECURITY_LOG_FOLDER = get_or_create_env_var(
    "SESSION_SECURITY_LOG_FOLDER", ACCESS_LOGS_FOLDER
)
SESSION_SECURITY_LOG_FOLDER = ensure_folder_within_app_directory(
    SESSION_SECURITY_LOG_FOLDER
)
SESSION_SECURITY_LOG_FILE_NAME = get_or_create_env_var(
    "SESSION_SECURITY_LOG_FILE_NAME", LOG_FILE_NAME
)
SESSION_SECURITY_DYNAMODB_LOG_TABLE_NAME = get_or_create_env_var(
    "SESSION_SECURITY_DYNAMODB_LOG_TABLE_NAME", ACCESS_LOG_DYNAMODB_TABLE_NAME
)

# Best-effort defence-in-depth: when invalidating a superseded session, also call Cognito's
# AdminUserGlobalSignOut for that username (invalidates refresh tokens; forces re-auth at the
# IdP on next token refresh - NOT an instant kill of an already-live ALB/session cookie).
# Requires the extra cognito-idp:AdminUserGlobalSignOut IAM permission.
SESSION_SECURITY_COGNITO_GLOBAL_SIGNOUT = convert_string_to_boolean(
    get_or_create_env_var("SESSION_SECURITY_COGNITO_GLOBAL_SIGNOUT", "False")
)

# Trust the X-Forwarded-For header for client IP resolution. Only enable this when the app is
# genuinely deployed behind a trusted reverse proxy/load balancer (e.g. ALB, CloudFront) that
# sets this header itself - otherwise a client could trivially spoof their reported IP.
TRUST_FORWARDED_FOR_HEADER = convert_string_to_boolean(
    get_or_create_env_var("TRUST_FORWARDED_FOR_HEADER", "False")
)

SHOW_FEEDBACK_BUTTONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_FEEDBACK_BUTTONS", "False")
)

SHOW_ALL_OUTPUTS_IN_OUTPUT_FOLDER = convert_string_to_boolean(
    get_or_create_env_var("SHOW_ALL_OUTPUTS_IN_OUTPUT_FOLDER", "True")
)

APPLY_DUPLICATES_TO_FILE_AUTOMATICALLY = convert_string_to_boolean(
    get_or_create_env_var("APPLY_DUPLICATES_TO_FILE_AUTOMATICALLY", "False")
)

SHOW_EXAMPLES = convert_string_to_boolean(
    get_or_create_env_var("SHOW_EXAMPLES", "True")
)
SHOW_AWS_EXAMPLES = convert_string_to_boolean(
    get_or_create_env_var("SHOW_AWS_EXAMPLES", "False")
)
SHOW_DIFFICULT_OCR_EXAMPLES = convert_string_to_boolean(
    get_or_create_env_var("SHOW_DIFFICULT_OCR_EXAMPLES", "False")
)

RUN_ALL_EXAMPLES_THROUGH_AWS = convert_string_to_boolean(
    get_or_create_env_var("RUN_ALL_EXAMPLES_THROUGH_AWS", "False")
)

FILE_INPUT_HEIGHT = int(get_or_create_env_var("FILE_INPUT_HEIGHT", "200"))

RUN_DIRECT_MODE = convert_string_to_boolean(
    get_or_create_env_var("RUN_DIRECT_MODE", "False")
)

# Direct mode configuration options
DIRECT_MODE_DEFAULT_USER = get_or_create_env_var(
    "DIRECT_MODE_DEFAULT_USER", ""
)  # Default username for cli/direct mode requests
DIRECT_MODE_TASK = get_or_create_env_var(
    "DIRECT_MODE_TASK", "redact"
)  # 'redact', 'deduplicate', 'summarise', 'textract', or 'combine_review_pdfs'
DIRECT_MODE_INPUT_FILE = get_or_create_env_var(
    "DIRECT_MODE_INPUT_FILE", ""
)  # Path to input file; for combine_review_pdfs use comma-separated paths (at least 2)
DIRECT_MODE_OUTPUT_DIR = get_or_create_env_var(
    "DIRECT_MODE_OUTPUT_DIR", OUTPUT_FOLDER
)  # Output directory
DIRECT_MODE_OUTPUT_DIR = ensure_folder_within_app_directory(DIRECT_MODE_OUTPUT_DIR)
DIRECT_MODE_DUPLICATE_TYPE = get_or_create_env_var(
    "DIRECT_MODE_DUPLICATE_TYPE", "pages"
)  # 'pages' or 'tabular'

# Additional direct mode configuration options for user customization
DIRECT_MODE_LANGUAGE = get_or_create_env_var(
    "DIRECT_MODE_LANGUAGE", DEFAULT_LANGUAGE
)  # Language for document processing
DIRECT_MODE_PII_DETECTOR = get_or_create_env_var(
    "DIRECT_MODE_PII_DETECTOR", LOCAL_PII_OPTION
)  # PII detection method
DIRECT_MODE_OCR_METHOD = get_or_create_env_var(
    "DIRECT_MODE_OCR_METHOD", "Local OCR"
)  # OCR method for PDF/image processing
DIRECT_MODE_OCR_FIRST_PASS_MAX_WORKERS = max(
    1,
    int(
        get_or_create_env_var(
            "DIRECT_MODE_OCR_FIRST_PASS_MAX_WORKERS",
            str(OCR_FIRST_PASS_MAX_WORKERS),
        )
    ),
)  # Max threads for OCR first pass in redact_image_pdf (1 = sequential)
DIRECT_MODE_SUMMARY_PAGE_GROUP_MAX_WORKERS = max(
    1,
    int(
        get_or_create_env_var(
            "DIRECT_MODE_SUMMARY_PAGE_GROUP_MAX_WORKERS",
            str(SUMMARY_PAGE_GROUP_MAX_WORKERS),
        )
    ),
)  # Max threads for page-group summarisation (1 = sequential)
DIRECT_MODE_PAGE_MIN = int(
    get_or_create_env_var("DIRECT_MODE_PAGE_MIN", str(DEFAULT_PAGE_MIN))
)  # First page to process
DIRECT_MODE_PAGE_MAX = int(
    get_or_create_env_var("DIRECT_MODE_PAGE_MAX", str(DEFAULT_PAGE_MAX))
)  # Last page to process
DIRECT_MODE_IMAGES_DPI = float(
    get_or_create_env_var("DIRECT_MODE_IMAGES_DPI", str(IMAGES_DPI))
)  # DPI for image processing
DIRECT_MODE_CHOSEN_LOCAL_OCR_MODEL = get_or_create_env_var(
    "DIRECT_MODE_CHOSEN_LOCAL_OCR_MODEL", DEFAULT_LOCAL_OCR_MODEL
)  # Local OCR model choice
DIRECT_MODE_PREPROCESS_LOCAL_OCR_IMAGES = convert_string_to_boolean(
    get_or_create_env_var(
        "DIRECT_MODE_PREPROCESS_LOCAL_OCR_IMAGES", str(PREPROCESS_LOCAL_OCR_IMAGES)
    )
)  # Preprocess images before OCR
DIRECT_MODE_COMPRESS_REDACTED_PDF = convert_string_to_boolean(
    get_or_create_env_var(
        "DIRECT_MODE_COMPRESS_REDACTED_PDF", str(COMPRESS_REDACTED_PDF)
    )
)  # Compress redacted PDF
DIRECT_MODE_RETURN_PDF_END_OF_REDACTION = convert_string_to_boolean(
    get_or_create_env_var(
        "DIRECT_MODE_RETURN_PDF_END_OF_REDACTION", str(RETURN_REDACTED_PDF)
    )
)  # Return PDF at end of redaction
DIRECT_MODE_EXTRACT_FORMS = convert_string_to_boolean(
    get_or_create_env_var("DIRECT_MODE_EXTRACT_FORMS", "False")
)  # Extract forms during Textract analysis
DIRECT_MODE_EXTRACT_TABLES = convert_string_to_boolean(
    get_or_create_env_var("DIRECT_MODE_EXTRACT_TABLES", "False")
)  # Extract tables during Textract analysis
DIRECT_MODE_EXTRACT_LAYOUT = convert_string_to_boolean(
    get_or_create_env_var("DIRECT_MODE_EXTRACT_LAYOUT", "False")
)  # Extract layout during Textract analysis
DIRECT_MODE_EXTRACT_SIGNATURES = convert_string_to_boolean(
    get_or_create_env_var("DIRECT_MODE_EXTRACT_SIGNATURES", "False")
)  # Extract signatures during Textract analysis
DIRECT_MODE_MATCH_FUZZY_WHOLE_PHRASE_BOOL = convert_string_to_boolean(
    get_or_create_env_var("DIRECT_MODE_MATCH_FUZZY_WHOLE_PHRASE_BOOL", "True")
)  # Match fuzzy whole phrase boolean
DIRECT_MODE_ANON_STRATEGY = get_or_create_env_var(
    "DIRECT_MODE_ANON_STRATEGY", DEFAULT_TABULAR_ANONYMISATION_STRATEGY
)  # Anonymisation strategy for tabular data
DIRECT_MODE_FUZZY_MISTAKES = int(
    get_or_create_env_var(
        "DIRECT_MODE_FUZZY_MISTAKES", str(DEFAULT_FUZZY_SPELLING_MISTAKES_NUM)
    )
)  # Number of fuzzy spelling mistakes allowed
DIRECT_MODE_SIMILARITY_THRESHOLD = float(
    get_or_create_env_var(
        "DIRECT_MODE_SIMILARITY_THRESHOLD", str(DEFAULT_DUPLICATE_DETECTION_THRESHOLD)
    )
)  # Similarity threshold for duplicate detection
DIRECT_MODE_MIN_WORD_COUNT = int(
    get_or_create_env_var("DIRECT_MODE_MIN_WORD_COUNT", str(DEFAULT_MIN_WORD_COUNT))
)  # Minimum word count for duplicate detection
DIRECT_MODE_MIN_CONSECUTIVE_PAGES = int(
    get_or_create_env_var(
        "DIRECT_MODE_MIN_CONSECUTIVE_PAGES", str(DEFAULT_MIN_CONSECUTIVE_PAGES)
    )
)  # Minimum consecutive pages for duplicate detection
DIRECT_MODE_GREEDY_MATCH = convert_string_to_boolean(
    get_or_create_env_var(
        "DIRECT_MODE_GREEDY_MATCH", str(USE_GREEDY_DUPLICATE_DETECTION)
    )
)  # Use greedy matching for duplicate detection
DIRECT_MODE_COMBINE_PAGES = convert_string_to_boolean(
    get_or_create_env_var("DIRECT_MODE_COMBINE_PAGES", str(DEFAULT_COMBINE_PAGES))
)  # Combine pages for duplicate detection
DIRECT_MODE_REMOVE_DUPLICATE_ROWS = convert_string_to_boolean(
    get_or_create_env_var(
        "DIRECT_MODE_REMOVE_DUPLICATE_ROWS", str(REMOVE_DUPLICATE_ROWS)
    )
)  # Remove duplicate rows in tabular data

# Textract Batch Operations Options
DIRECT_MODE_TEXTRACT_ACTION = get_or_create_env_var(
    "DIRECT_MODE_TEXTRACT_ACTION", ""
)  # Textract action for batch operations
DIRECT_MODE_JOB_ID = get_or_create_env_var(
    "DIRECT_MODE_JOB_ID", ""
)  # Job ID for Textract operations

# AgentCore Harness agentic redaction (DIRECT_MODE_TASK=agentic_redact)
DIRECT_MODE_AGENT_INSTRUCTIONS = get_or_create_env_var(
    "DIRECT_MODE_AGENT_INSTRUCTIONS", ""
)  # Bullet-point redaction requirements (same as the Gradio instructions box)
DIRECT_MODE_AGENT_INSTRUCTIONS_FILE = get_or_create_env_var(
    "DIRECT_MODE_AGENT_INSTRUCTIONS_FILE", ""
)  # UTF-8 text file; used when DIRECT_MODE_AGENT_INSTRUCTIONS is empty

# Lambda-specific configuration options
LAMBDA_POLL_INTERVAL = int(
    get_or_create_env_var("LAMBDA_POLL_INTERVAL", "30")
)  # Polling interval in seconds for Textract job status
LAMBDA_MAX_POLL_ATTEMPTS = int(
    get_or_create_env_var("LAMBDA_MAX_POLL_ATTEMPTS", "120")
)  # Maximum number of polling attempts for Textract job completion
LAMBDA_PREPARE_IMAGES = convert_string_to_boolean(
    get_or_create_env_var("LAMBDA_PREPARE_IMAGES", "True")
)  # Prepare images for OCR processing
LAMBDA_EXTRACT_SIGNATURES = convert_string_to_boolean(
    get_or_create_env_var("LAMBDA_EXTRACT_SIGNATURES", "False")
)  # Extract signatures during Textract analysis
LAMBDA_DEFAULT_USERNAME = get_or_create_env_var(
    "LAMBDA_DEFAULT_USERNAME", "lambda_user"
)  # Default username for Lambda operations


### ALLOW LIST

GET_DEFAULT_ALLOW_LIST = convert_string_to_boolean(
    get_or_create_env_var("GET_DEFAULT_ALLOW_LIST", "False")
)

ALLOW_LIST_PATH = get_or_create_env_var(
    "ALLOW_LIST_PATH", ""
)  # config/default_allow_list.csv

S3_ALLOW_LIST_PATH = get_or_create_env_var(
    "S3_ALLOW_LIST_PATH", ""
)  # default_allow_list.csv # This is a path within the DOCUMENT_REDACTION_BUCKET

if ALLOW_LIST_PATH:
    OUTPUT_ALLOW_LIST_PATH = ALLOW_LIST_PATH
else:
    OUTPUT_ALLOW_LIST_PATH = "config/default_allow_list.csv"

### DENY LIST

GET_DEFAULT_DENY_LIST = convert_string_to_boolean(
    get_or_create_env_var("GET_DEFAULT_DENY_LIST", "False")
)

S3_DENY_LIST_PATH = get_or_create_env_var(
    "S3_DENY_LIST_PATH", ""
)  # default_deny_list.csv # This is a path within the DOCUMENT_REDACTION_BUCKET

DENY_LIST_PATH = get_or_create_env_var(
    "DENY_LIST_PATH", ""
)  # config/default_deny_list.csv

if DENY_LIST_PATH:
    OUTPUT_DENY_LIST_PATH = DENY_LIST_PATH
else:
    OUTPUT_DENY_LIST_PATH = "config/default_deny_list.csv"

### WHOLE PAGE REDACTION LIST

GET_DEFAULT_WHOLE_PAGE_REDACTION_LIST = get_or_create_env_var(
    "GET_DEFAULT_WHOLE_PAGE_REDACTION_LIST", "False"
)

S3_WHOLE_PAGE_REDACTION_LIST_PATH = get_or_create_env_var(
    "S3_WHOLE_PAGE_REDACTION_LIST_PATH", ""
)  # default_whole_page_redaction_list.csv # This is a path within the DOCUMENT_REDACTION_BUCKET

WHOLE_PAGE_REDACTION_LIST_PATH = get_or_create_env_var(
    "WHOLE_PAGE_REDACTION_LIST_PATH", ""
)  # config/default_whole_page_redaction_list.csv

if WHOLE_PAGE_REDACTION_LIST_PATH:
    OUTPUT_WHOLE_PAGE_REDACTION_LIST_PATH = WHOLE_PAGE_REDACTION_LIST_PATH
else:
    OUTPUT_WHOLE_PAGE_REDACTION_LIST_PATH = (
        "config/default_whole_page_redaction_list.csv"
    )

###
# COST CODE OPTIONS
###

SHOW_COSTS = convert_string_to_boolean(get_or_create_env_var("SHOW_COSTS", "False"))

GET_COST_CODES = convert_string_to_boolean(
    get_or_create_env_var("GET_COST_CODES", "False")
)

SHOW_COSTS_ACCORDION_OPEN = convert_string_to_boolean(
    get_or_create_env_var("SHOW_COSTS_ACCORDION_OPEN", "False")
)  # Whether the costs accordion is open by default

DEFAULT_COST_CODE = get_or_create_env_var("DEFAULT_COST_CODE", "")

COST_CODES_PATH = get_or_create_env_var(
    "COST_CODES_PATH", ""
)  # 'config/COST_CENTRES.csv' # file should be a csv file with a single table in it that has two columns with a header. First column should contain cost codes, second column should contain a name or description for the cost code

S3_COST_CODES_PATH = get_or_create_env_var(
    "S3_COST_CODES_PATH", ""
)  # COST_CENTRES.csv # This is a path within the DOCUMENT_REDACTION_BUCKET

# A default path in case s3 cost code location is provided but no local cost code location given
if COST_CODES_PATH:
    OUTPUT_COST_CODES_PATH = COST_CODES_PATH
else:
    OUTPUT_COST_CODES_PATH = "config/cost_codes.csv"

ENFORCE_COST_CODES = convert_string_to_boolean(
    get_or_create_env_var("ENFORCE_COST_CODES", "False")
)
# If you have cost codes listed, is it compulsory to choose one before redacting?

if ENFORCE_COST_CODES:
    GET_COST_CODES = True

COST_CODE_ACCORDION_OPEN = convert_string_to_boolean(
    get_or_create_env_var("COST_CODE_ACCORDION_OPEN", "True")
)

SESSION_DEFAULT_COST_CODES_FILENAME = get_or_create_env_var(
    "SESSION_DEFAULT_COST_CODES_FILENAME", "session_default_cost_codes.csv"
)

SHOW_SET_DEFAULT_COST_CODE_BUTTON = convert_string_to_boolean(
    get_or_create_env_var("SHOW_SET_DEFAULT_COST_CODE_BUTTON", "True")
)

###
# WHOLE DOCUMENT API OPTIONS
###

SHOW_WHOLE_DOCUMENT_TEXTRACT_CALL_OPTIONS = convert_string_to_boolean(
    get_or_create_env_var("SHOW_WHOLE_DOCUMENT_TEXTRACT_CALL_OPTIONS", "False")
)  # This feature not currently implemented

TEXTRACT_WHOLE_DOCUMENT_ANALYSIS_BUCKET = get_or_create_env_var(
    "TEXTRACT_WHOLE_DOCUMENT_ANALYSIS_BUCKET", ""
)

TEXTRACT_WHOLE_DOCUMENT_ANALYSIS_INPUT_SUBFOLDER = get_or_create_env_var(
    "TEXTRACT_WHOLE_DOCUMENT_ANALYSIS_INPUT_SUBFOLDER", "input"
)

TEXTRACT_WHOLE_DOCUMENT_ANALYSIS_OUTPUT_SUBFOLDER = get_or_create_env_var(
    "TEXTRACT_WHOLE_DOCUMENT_ANALYSIS_OUTPUT_SUBFOLDER", "output"
)

LOAD_PREVIOUS_TEXTRACT_JOBS_S3 = convert_string_to_boolean(
    get_or_create_env_var("LOAD_PREVIOUS_TEXTRACT_JOBS_S3", "False")
)
# Whether or not to load previous Textract jobs from S3

TEXTRACT_JOBS_S3_LOC = get_or_create_env_var(
    "TEXTRACT_JOBS_S3_LOC", "output"
)  # Subfolder in the DOCUMENT_REDACTION_BUCKET where the Textract jobs are stored

TEXTRACT_JOBS_S3_INPUT_LOC = get_or_create_env_var(
    "TEXTRACT_JOBS_S3_INPUT_LOC", "input"
)  # Subfolder in the DOCUMENT_REDACTION_BUCKET where the Textract jobs are stored

TEXTRACT_JOBS_LOCAL_LOC = get_or_create_env_var(
    "TEXTRACT_JOBS_LOCAL_LOC", "output"
)  # Local subfolder where the Textract jobs are stored

DAYS_TO_DISPLAY_WHOLE_DOCUMENT_JOBS = int(
    get_or_create_env_var("DAYS_TO_DISPLAY_WHOLE_DOCUMENT_JOBS", "7")
)  # How many days into the past should whole document Textract jobs be displayed? After that, the data is not deleted from the Textract jobs csv, but it is just filtered out. Included to align with S3 buckets where the file outputs will be automatically deleted after X days.

###
# Pi agent options
###
AGENT_GRADIO_TITLE = get_or_create_env_var(
    "AGENT_GRADIO_TITLE", "Agentic Document Redaction"
)

DEFAULT_AGENT_INTRO_TEXT = f"""# {AGENT_GRADIO_TITLE}

Upload a document, add redaction requirements, and start a task. The Pi agent orchestrates redaction using skills in this repository. See the [User Guide]({USER_GUIDE_URL}) for the further information about the underlying Document Redaction App.

NOTE: Outputs are not guaranteed complete — review all redacted material **by a human** before use."""

AGENT_INTRO_TEXT = _load_intro_text(
    "AGENT_INTRO_TEXT",
    DEFAULT_AGENT_INTRO_TEXT,
    format_kwargs={
        "USER_GUIDE_URL": USER_GUIDE_URL,
        "AGENT_GRADIO_TITLE": AGENT_GRADIO_TITLE,
    },
)


# Pi workspace: set by bootstrap_pi_config, compose, or HF Dockerfile — not a global default here.
AGENT_WORKSPACE_DIR = get_or_create_env_var("AGENT_WORKSPACE_DIR", "")


def resolve_pi_default_provider_fallback() -> str:
    """Fallback when ``AGENT_DEFAULT_PROVIDER`` is unset (profile-aware)."""
    profile = os.environ.get("AGENT_DEPLOYMENT_PROFILE", "local-docker").strip().lower()
    if profile == "hf-space":
        return "google-gemini"
    if profile == "aws-ecs":
        return "amazon-bedrock"
    return "llama-cpp"


def resolve_pi_default_model_fallback() -> str:
    """Fallback when ``AGENT_DEFAULT_MODEL`` is unset (profile-aware)."""
    profile = os.environ.get("AGENT_DEPLOYMENT_PROFILE", "local-docker").strip().lower()
    if profile == "hf-space":
        return "gemini-flash-lite-latest"
    if profile == "aws-ecs":
        return "anthropic.claude-sonnet-4-6"
    return ""


AGENT_DEFAULT_PROVIDER = get_or_create_env_var(
    "AGENT_DEFAULT_PROVIDER", resolve_pi_default_provider_fallback()
)  # Default Pi orchestration backend: llama-cpp | google-gemini | amazon-bedrock
_pi_default_model = resolve_pi_default_model_fallback()
if os.environ.get("AGENT_DEFAULT_MODEL") is None and _pi_default_model:
    os.environ["AGENT_DEFAULT_MODEL"] = _pi_default_model
AGENT_DEFAULT_MODEL = os.environ.get("AGENT_DEFAULT_MODEL") or ""
AGENT_VLM_MODEL = get_or_create_env_var("AGENT_VLM_MODEL", "gemini-flash-lite-latest")
AGENT_DEFAULT_OCR_METHOD = get_or_create_env_var(
    "AGENT_DEFAULT_OCR_METHOD", "tesseract"
)
AGENT_DEFAULT_PII_METHOD = get_or_create_env_var("AGENT_DEFAULT_PII_METHOD", "Local")
DOC_REDACTION_GRADIO_URL = get_or_create_env_var(
    "DOC_REDACTION_GRADIO_URL", "http://127.0.0.1:7860"
)
AGENT_UI_TITLE = AGENT_GRADIO_TITLE
_pi_port_default = (
    "7860"
    if os.environ.get("AGENT_DEPLOYMENT_PROFILE", "local-docker").strip().lower()
    == "hf-space"
    else "7862"
)
AGENT_UI_PORT = int(os.environ.get("AGENT_UI_PORT", _pi_port_default))
# Subpath when Pi sits behind ALB path routing (e.g. /pi on CloudFront). CDK sets on ECS.
AGENT_ROOT_PATH = get_or_create_env_var("AGENT_ROOT_PATH", "")

AGENT_UI_HOST = os.environ.get("AGENT_UI_HOST", "0.0.0.0")

_thinking_default = (
    "true"
    if os.environ.get("AGENT_DEPLOYMENT_PROFILE", "local-docker").strip().lower()
    == "hf-space"
    else "false"
)
SHOW_THINKING = os.environ.get(
    "AGENT_GRADIO_SHOW_THINKING", _thinking_default
).lower() in {
    "1",
    "true",
    "yes",
}
SHOW_TOOL_OUTPUT = os.environ.get("AGENT_GRADIO_SHOW_TOOL_OUTPUT", "true").lower() in {
    "1",
    "true",
    "yes",
}
TOOL_OUTPUT_MAX = int(os.environ.get("AGENT_GRADIO_TOOL_OUTPUT_MAX", "12000"))
ACTIVITY_MAX_LINES = int(os.environ.get("AGENT_GRADIO_ACTIVITY_MAX_LINES", "50"))
THINKING_DISPLAY_MAX = int(os.environ.get("AGENT_GRADIO_THINKING_MAX_CHARS", "16000"))
THINKING_PANEL_CSS = """
.thinking-panel textarea {
    max-height: 280px !important;
    overflow-y: auto !important;
}
"""
# Pi agent: Gemini quota / rate-limit retries (Gradio loop + Pi settings.json).
# AGENT_MAX_RETRIES is the preferred name; AGENT_QUOTA_RETRY_ATTEMPTS is a legacy alias.
if os.environ.get("AGENT_QUOTA_RETRY_ATTEMPTS") is not None:
    QUOTA_RETRY_ATTEMPTS = int(os.environ["AGENT_QUOTA_RETRY_ATTEMPTS"])
else:
    QUOTA_RETRY_ATTEMPTS = int(get_or_create_env_var("AGENT_MAX_RETRIES", "5"))
QUOTA_RETRY_DELAY_S = int(get_or_create_env_var("AGENT_QUOTA_RETRY_DELAY_S", "60"))
QUOTA_CONTINUE_PROMPT = (
    "Continue the redaction task from where you left off. "
    "Do not re-read skills or repeat completed tool steps unless required."
)
EMPTY_SEND_WITH_FILE_HINT = (
    "To start redaction, click **Start redaction task** below the chat."
)

###
# Config vars output format
###

# Convert string environment variables to string or list
CSV_ACCESS_LOG_HEADERS = _get_env_list(CSV_ACCESS_LOG_HEADERS)
if not CSV_ACCESS_LOG_HEADERS:
    CSV_ACCESS_LOG_HEADERS = list(ACCESS_LOG_UNIFIED_HEADERS)
CSV_FEEDBACK_LOG_HEADERS = _get_env_list(CSV_FEEDBACK_LOG_HEADERS)
CSV_USAGE_LOG_HEADERS = _get_env_list(CSV_USAGE_LOG_HEADERS)

DYNAMODB_ACCESS_LOG_HEADERS = _get_env_list(DYNAMODB_ACCESS_LOG_HEADERS)
if not DYNAMODB_ACCESS_LOG_HEADERS:
    DYNAMODB_ACCESS_LOG_HEADERS = list(ACCESS_LOG_UNIFIED_HEADERS)
DYNAMODB_FEEDBACK_LOG_HEADERS = _get_env_list(DYNAMODB_FEEDBACK_LOG_HEADERS)
DYNAMODB_PI_USAGE_LOG_HEADERS = _get_env_list(DYNAMODB_PI_USAGE_LOG_HEADERS)
CSV_PI_USAGE_LOG_HEADERS = _get_env_list(CSV_PI_USAGE_LOG_HEADERS)
DYNAMODB_USAGE_LOG_HEADERS = _get_env_list(DYNAMODB_USAGE_LOG_HEADERS)
if CHOSEN_COMPREHEND_ENTITIES:
    CHOSEN_COMPREHEND_ENTITIES = _get_env_list(CHOSEN_COMPREHEND_ENTITIES)
if FULL_COMPREHEND_ENTITY_LIST:
    FULL_COMPREHEND_ENTITY_LIST = _get_env_list(FULL_COMPREHEND_ENTITY_LIST)
if FULL_LLM_ENTITY_LIST:
    FULL_LLM_ENTITY_LIST = _get_env_list(FULL_LLM_ENTITY_LIST)
if CHOSEN_LLM_ENTITIES:
    CHOSEN_LLM_ENTITIES = _get_env_list(CHOSEN_LLM_ENTITIES)
if CHOSEN_REDACT_ENTITIES:
    CHOSEN_REDACT_ENTITIES = _get_env_list(CHOSEN_REDACT_ENTITIES)
if FULL_ENTITY_LIST:
    FULL_ENTITY_LIST = _get_env_list(FULL_ENTITY_LIST)
if GLINER_DETERMINISTIC_ENTITIES:
    GLINER_DETERMINISTIC_ENTITIES = _get_env_list(GLINER_DETERMINISTIC_ENTITIES)
if FULL_GLINER_ENTITY_LIST:
    FULL_GLINER_ENTITY_LIST = _get_env_list(FULL_GLINER_ENTITY_LIST)
if CHOSEN_GLINER_ENTITIES:
    CHOSEN_GLINER_ENTITIES = _get_env_list(CHOSEN_GLINER_ENTITIES)

SHOW_CUSTOM_VLM_ENTITIES = convert_string_to_boolean(
    get_or_create_env_var("SHOW_CUSTOM_VLM_ENTITIES", "False")
)

if SHOW_CUSTOM_VLM_ENTITIES and (
    SHOW_VLM_MODEL_OPTIONS
    or SHOW_INFERENCE_SERVER_VLM_OPTIONS
    or SHOW_BEDROCK_VLM_MODELS
):
    FULL_ENTITY_LIST.extend(["CUSTOM_VLM_FACES", "CUSTOM_VLM_SIGNATURE"])
    FULL_COMPREHEND_ENTITY_LIST.extend(["CUSTOM_VLM_FACES", "CUSTOM_VLM_SIGNATURE"])
    FULL_LLM_ENTITY_LIST.extend(["CUSTOM_VLM_FACES", "CUSTOM_VLM_SIGNATURE"])

if DEFAULT_TEXT_COLUMNS:
    DEFAULT_TEXT_COLUMNS = _get_env_list(DEFAULT_TEXT_COLUMNS)
if DEFAULT_EXCEL_SHEETS:
    DEFAULT_EXCEL_SHEETS = _get_env_list(DEFAULT_EXCEL_SHEETS)

if CUSTOM_ENTITIES:
    CUSTOM_ENTITIES = _get_env_list(CUSTOM_ENTITIES)

if DEFAULT_HANDWRITE_SIGNATURE_CHECKBOX:
    DEFAULT_HANDWRITE_SIGNATURE_CHECKBOX = _get_env_list(
        DEFAULT_HANDWRITE_SIGNATURE_CHECKBOX
    )

if ALLOWED_ORIGINS:
    ALLOWED_ORIGINS = _get_env_list(ALLOWED_ORIGINS)

if ALLOWED_HOSTS:
    ALLOWED_HOSTS = _get_env_list(ALLOWED_HOSTS)

if textract_language_choices:
    textract_language_choices = _get_env_list(textract_language_choices)
if aws_comprehend_language_choices:
    aws_comprehend_language_choices = _get_env_list(aws_comprehend_language_choices)

if MAPPED_LANGUAGE_CHOICES:
    MAPPED_LANGUAGE_CHOICES = _get_env_list(MAPPED_LANGUAGE_CHOICES)
if LANGUAGE_CHOICES:
    LANGUAGE_CHOICES = _get_env_list(LANGUAGE_CHOICES)

LANGUAGE_MAP = dict(zip(MAPPED_LANGUAGE_CHOICES, LANGUAGE_CHOICES))
