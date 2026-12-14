---
title: Document redaction
emoji: 📝
colorFrom: blue
colorTo: yellow
sdk: docker
app_file: app.py
pinned: false
license: agpl-3.0
short_description: OCR / redact PDF documents and tabular data
---
# Document redaction (doc_redaction)

<a href="https://pypi.org/project/doc-redaction/" target="_blank"><img alt="PyPI - Version" src="https://img.shields.io/pypi/v/doc-redaction"></a> 

Redact personally identifiable information (PII) from documents (PDF, PNG, JPG), Word files (DOCX), or tabular data (XLSX/CSV/Parquet). Please see the [User Guide](https://seanpedrick-case.github.io/doc_redaction/src/user_guide.html) for a full walkthrough of all the features in the app.

---

## 🚀 Quick Start - Installation and first run

Follow these instructions to get the document redaction application running on your local machine.

### 1. Installation

#### Option 1 - Recommended: Install from source repo

Clone the repository and install in editable mode:

```bash
git clone https://github.com/seanpedrick-case/doc_redaction.git
cd doc_redaction
pip install -e .
```

##### Install extras (Paddle, GLiNER, or Transformers/Torch VLM)

To install with PaddleOCR (with a transformers backend as of v2.4.0):

```bash
pip install -e ".[paddle]"
```


If you want to run VLMs / LLMs with the transformers package:

```bash
pip install -e ".[vlm]"
```


Note that the versions of both PaddleOCR and Torch installed by default are the CPU-only versions. If you want to install the GPU-enabled version of torch, it is advised to install the following version:
```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
```

##### Install the GLiNER PII detection extra

To use the local zero-shot NER PII detection option ("GLiNER (local)" in the PII detection dropdown):

```bash
pip install -e ".[gliner]"
```

This installs the `gliner` package (torch/transformers are already core dependencies). The model weights are downloaded from Hugging Face on first use — set `GLINER_MODEL_NAME` (e.g. `urchade/gliner_multi-v2.1` for multilingual, or `nvidia/gliner-PII` for English PII/PHI fine-tuned) in `config/app_config.env`, and enable the UI option with `SHOW_GLINER_PII_OPTIONS=True`. Further settings (`GLINER_DEVICE`, `GLINER_SCORE_THRESHOLD`, `GLINER_BATCH_SIZE`, `GLINER_MAX_WORDS_PER_CHUNK`, `GLINER_LABEL_MAP`) are documented in `config/app_config.env.example`. In Docker, the main `Dockerfile` installs GLiNER when built with the `INSTALL_GLINER=True` build arg (enabled by default in `docker-compose_llama_agentic.yml`).

#### Option 2 - Install from PyPI

Create a virtual environment (recommended) and install **doc_redaction**.

```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

The package is published on PyPI as **`doc-redaction`** (import name **`doc_redaction`**):

```bash
pip install doc_redaction
```

Optional extras (same as in `pyproject.toml`). For installing paddleOCR:

```bash
pip install "doc_redaction[paddle]"
```

For running VLMs / LLMs with the transformers package:

```bash
pip install "doc_redaction[vlm]"
```

For the local GLiNER zero-shot PII detection option:

```bash
pip install "doc_redaction[gliner]"
```

For programmatic use (CLI-first API matching Gradio `api_name` routes), see **[Python Package usage (Python)](https://seanpedrick-case.github.io/doc_redaction/src/python_package_usage.html)**. The console script **`cli_redact`** is available after install.

**Web UI from a PyPI install:** You *can* start the Gradio UI after `pip install doc_redaction` by running (note that the prerequisites tesseract and poppler will need to be correctly installed following step 2 below):

```bash
python -m app
```

**Important: your working directory matters.** When you run `python -m app`, the app treats your *current folder* as the “app folder”:

- It will look for configuration at `config/app_config.env` *relative to the folder you run it from* (and `python -m doc_redaction.install_deps` will also write `config/app_config.env` there).
- It may create new folders in that location (for example `config/`, `output/`, `input/`, `logs/`, `usage/`, `feedback/`, and temporary/cache folders depending on your settings).
- The UI example files and bundled assets are packaged with the PyPI install (they live inside the installed `doc_redaction` package). If you run from a “random” directory after a PyPI install, the app can still locate its packaged examples; your working directory mainly affects where `config/`, `input/`, `output/`, logs, and temp folders are created.

In practice, the **smoothest UI experience** (examples, bundled assets, docs links, predictable relative paths) is still usually via a **repository checkout** or **Docker**, but PyPI install is sufficient to launch the UI as long as you run it from a suitable working folder and have the system dependencies available (or run `python -m doc_redaction.install_deps` first).

#### Option 3 - Docker installation

The doc_redaction Redaction app can be installed by using the [Dockerfile](https://github.com/seanpedrick-case/doc_redaction/blob/main/Dockerfile) or Docker compose files ([llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://docs.vllm.ai/en/stable/)) provided in the repo.

##### With Llama.cpp / vLLM inference server

The project now has Docker and Docker compose files available to pair running the Redaction app with local inference servers powered by [llama.cpp](https://github.com/ggml-org/llama.cpp), or [vLLM](https://docs.vllm.ai/en/stable/). Llama.cpp is more flexible than vLLM for low VRAM systems, as Llama.cpp will offload to cpu/system RAM automatically rather than failing as vLLM tends to do.

For Llama.cpp, you can use the [docker-compose_llama.yml](https://github.com/seanpedrick-case/doc_redaction/blob/main/docker-compose_llama.yml) file, and for vLLM, you can use the [docker-compose_vllm.yml](https://github.com/seanpedrick-case/doc_redaction/blob/main/docker-compose_vllm.yml) file. To run, Docker / Docker Desktop should be installed, and then you can run the commands suggested in the top of the files to run the servers.

You will need ~40 GB of disk space to run everything depending on the model chosen from the compose file. For the vLLM server, you will need 24 GB VRAM. For the Llama.cpp server, 24 GB VRAM is needed to run at full speed, but the n-gpu-layers and n-cpu-moe parameters in the Docker compose file can be adjusted to fit into your system. I would suggest that 8 GB VRAM is needed as a bare minimum for decent inference speed. See the [Unsloth guide](https://unsloth.ai/docs/models/qwen3.5) for more details on working with GGUF files for Qwen 3.5.

##### Without Llama.cpp / vLLM inference server

If you want a working Docker installation without GPU support, you can install from the [Dockerfile](https://github.com/seanpedrick-case/doc_redaction/blob/main/Dockerfile) in the repo. A working example of this, with the CPU version of PaddleOCR, can be found on [Hugging Face](https://huggingface.co/spaces/seanpedrickcase/document_redaction). You can adjust the INSTALL_PADDLEOCR, PADDLE_GPU_ENABLED, INSTALL_VLM, INSTALL_GLINER, and TORCH_GPU_ENABLED config variables to adjust for PaddleOCR, GLiNER PII detection, and Transformers packages for local VLM support. Note that GPU-enabled PaddleOCR, and GPU-enabled Transformers/Torch often don't work well together, which is one reason why a Llama.cpp/vLLM inference server Docker installation option is provided below.

The main [Dockerfile](https://github.com/seanpedrick-case/doc_redaction/blob/main/Dockerfile) produces two final images via build targets: **`gradio`** (default web UI, non-root user, named volumes for writable paths) and **`lambda`** (AWS Lambda handler). Build examples:

```bash
docker build -f Dockerfile --target gradio -t doc-redaction-gradio .
docker build -f Dockerfile --target lambda -t doc-redaction-lambda .
```

#### Option 4 - Installation on AWS with CDK

The repo contains a [CDK folder](https://github.com/seanpedrick-case/doc_redaction/tree/main/cdk), that contains all the files you need to setup and deploy to an AWS environment with CDK. The installation wizard is [cdk_install.py](https://github.com/seanpedrick-case/doc_redaction/blob/main/cdk/cdk_install.py), which provides a number of options to deploy the Document Redaction App to AWS for demonstration or production. CDK-specific notes (including CloudFront CSP/CORS and the post-deploy refresh deploy) are in [cdk/README.md](cdk/README.md). More details on CDK deployment can be found in the [Installation Guide](https://seanpedrick-case.github.io/doc_redaction/src/installation_guide.html).

### 2. Install prerequisites: Tesseract and Poppler

This application relies on two external tools for OCR (Tesseract) and PDF processing (Poppler). If not using a Docker-based deployment, you will need to install them on your system before proceeding. To run the Document Redaction app successfully, these tools need to be installed and either 1. added to PATH, or 2. be in a folder that is directly referenced in the config/app_config.env file with the variables TESSERACT_FOLDER and POPPLER_FOLDER (defined [here](https://github.com/seanpedrick-case/doc_redaction/blob/main/tools/config.py) if you want to see the code). The instructions below will guide you through different ways to install these dependencies.

---

#### Automated dependency setup (recommended)

If you **don’t have admin rights** (or you just want the simplest setup), you can have the project download and configure **Tesseract** and **Poppler** into a local `redaction_deps/` folder inside the doc_redaction folder.

You need the installer script available first, which means either:

- **Repository checkout**: `git clone ...` and run the command from the repo root (recommended for the web UI), or
- **PyPI install**: `pip install doc_redaction` and run from a writable folder where you want `redaction_deps/` and `config/app_config.env` to be created/updated.

From the repository root (or your chosen working folder) after creating/activating your venv and installing Python requirements:

```bash
python -m doc_redaction.install_deps
```

This writes `TESSERACT_FOLDER` / `POPPLER_FOLDER` into `config/app_config.env` so the app can find the binaries without you editing your system PATH.

To just check whether your machine can already see the tools:

```bash
python -m doc_redaction.install_deps --verify-only
```

#### **On Windows**

If you don’t use the automated setup above, you can install the dependencies manually by downloading installers and adding the programs to your system's PATH.

1.  **Install Tesseract OCR:**
    *   Download the installer from the official Tesseract at [UB Mannheim page](https://github.com/UB-Mannheim/tesseract/wiki) (e.g., `tesseract-ocr-w64-setup-v5.X.X...exe`).
    *   Run the installer.
    *   **IMPORTANT:** During installation, ensure you select the option to "Add Tesseract to system PATH for all users" or a similar option. This is crucial for the application to find the Tesseract executable.


2.  **Install Poppler:**
    *   Download the latest Poppler binary for Windows. A common source is the [Poppler for Windows](https://github.com/oschwartz10612/poppler-windows) GitHub releases page. Download the `.zip` file (e.g., `poppler-25.07.0-win.zip`).
    *   Extract the contents of the zip file to a permanent location on your computer, for example, `C:\Program Files\poppler\`.
    *   You must add the `bin` folder from your Poppler installation to your system's PATH environment variable.
        *   Search for "Edit the system environment variables" in the Windows Start Menu and open it.
        *   Click the "Environment Variables..." button.
        *   In the "System variables" section, find and select the `Path` variable, then click "Edit...".
        *   Click "New" and add the full path to the `bin` directory inside your Poppler folder (e.g., `C:\Program Files\poppler\poppler-24.02.0\bin`).
        *   Click OK on all windows to save the changes.

    To verify, open a new Command Prompt and run `tesseract --version` and `pdftoppm -v`. If they both return version information, you have successfully installed the prerequisites.
---

#### **On Linux (Debian/Ubuntu)**

Open your terminal and run the following command to install Tesseract and Poppler:

```bash
sudo apt-get update && sudo apt-get install -y tesseract-ocr poppler-utils
```

#### **On Linux (Fedora/CentOS/RHEL)**

Open your terminal and use the `dnf` or `yum` package manager:

```bash
sudo dnf install -y tesseract poppler-utils
```
---

### 3. Run the Application

With all dependencies installed, you can now start the Gradio application GUI. For a guide on how to use this, please go [here](https://seanpedrick-case.github.io/doc_redaction/src/user_guide.html).

```bash
python app.py
```

After running the command, the application will start, and you will see a local URL in your terminal (usually `http://127.0.0.1:7860`).

Open this URL in your web browser to use the document redaction tool

### Agentic redaction (Pi, LangGraph, AgentCore)

The [agent-redact/](https://github.com/seanpedrick-case/doc_redaction/tree/main/agent-redact) folder adds a separate Gradio UI that orchestrates redaction (Pass 1 review CSV, optional Pass 2 VLM, `/review_apply`) against the main doc_redaction app. Heavy OCR and PII detection stay in the main app; the agent UI only drives the workflow.

Choose the orchestration backend with `AGENT_ORCHESTRATOR` in [`config/agent.env`](https://github.com/seanpedrick-case/doc_redaction/blob/main/config/agent.env.example) (copy from `config/agent.env.example`):

| `AGENT_ORCHESTRATOR` | Runtime | Typical use |
|----------------------|---------|-------------|
| **`pi`** (default) | [Pi](https://github.com/earendil-works/pi) coding agent (`pi --mode rpc`) | Full bash + skills; [Hugging Face Space](https://huggingface.co/spaces/seanpedrickcase/agentic_document_redaction); local Docker / ECS |
| **`langgraph`** | LangGraph ReAct agent in [`redaction_langgraph/`](https://github.com/seanpedrick-case/doc_redaction/tree/main/agent-redact/redaction_langgraph) | Same Docker image as Pi; curated Python tools only (no shell); local llama.cpp, Gemini, or Bedrock |
| **`agentcore`** | [Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/) **Runtime** | Managed AWS runtime wrapping the LangGraph bundle; the Gradio UI proxies prompts via `AGENTCORE_RUNTIME_URL` |
| **`agentcore-harness`** | Bedrock AgentCore **Harness** | Console-managed loop (`AGENTCORE_HARNESS_ARN`); Pi-like skills/shell; S3 file bridge for uploads |

The Gradio agent UI and the Pi / LangGraph in-container runtimes share one multi-stage image at [agent-redact/pi-agent/Dockerfile](https://github.com/seanpedrick-case/doc_redaction/blob/main/agent-redact/pi-agent/Dockerfile). It uses the same Python 3.12 slim base as the main app; a small Node stage installs the `pi` CLI, which is copied into the runtime image.

| Build target | Typical use |
|--------------|-------------|
| **`dev`** | Local development with [docker-compose_llama_agentic.yml](https://github.com/seanpedrick-case/doc_redaction/blob/main/docker-compose_llama_agentic.yml) — the repo is bind-mounted; only Pi CLI + Python deps are in the image. |
| **`runtime`** | [Hugging Face Space](https://huggingface.co/spaces/seanpedrickcase/agentic_document_redaction) and AWS ECS — agent code is baked in; runs as non-root `user` with **named volumes** for workspace, uploads, and session dirs (read-only root filesystem friendly). |

Build from the repository root:

```bash
docker build -f agent-redact/pi-agent/Dockerfile --target dev -t pi-agent-dev .
docker build -f agent-redact/pi-agent/Dockerfile --target runtime -t pi-agent-runtime .
```

**LangGraph (in-container).** Set `AGENT_ORCHESTRATOR=langgraph` in `config/agent.env` (or compose) and start the same `agent*` compose service as for Pi. Optional: `LANGGRAPH_REQUIRE_REVIEW_APPROVAL=true` to gate `/review_apply` until the agent calls an explicit approve tool. A headless Pass 1 spike is `python agent-redact/redaction_langgraph/headless_pass1.py --pdf path/to.pdf --direct-tool`. Optional tracing (Arize AX / Phoenix) lives under [`app_evals/`](https://github.com/seanpedrick-case/doc_redaction/tree/main/app_evals).

**Bedrock AgentCore.** Deploy the LangGraph agent as a managed runtime, then point the Gradio UI at it:

```bash
AGENT_ORCHESTRATOR=agentcore
AGENTCORE_RUNTIME_URL=https://bedrock-agentcore.<region>.amazonaws.com/runtimes/<URL-encoded-ARN>
```

The CDK demo installer can also build an ARM64 runtime image and create the AgentCore resource (`python cdk/cdk_install.py --profile demo --enable-agentic --enable-agentcore-cdk-deploy`). For a console Harness instead of the LangGraph bundle, use `AGENT_ORCHESTRATOR=agentcore-harness` with `AGENTCORE_HARNESS_ARN`. Full deploy, auth, and troubleshooting: [agent-redact/agentcore/README.md](https://github.com/seanpedrick-case/doc_redaction/blob/main/agent-redact/agentcore/README.md).

**AgentCore Harness inside the main app (single container).** Without the separate agent UI, the main app can drive an AgentCore Harness directly. The harness calls the app's redaction functions as inline tools that run in the main container. Set these in `config/app_config.env`:

| Variable | Purpose |
|----------|---------|
| `USE_AGENTCORE` | `True` shows the *AI agent redaction instructions* box on the Redact tab and registers the `agentic_redact` API |
| `AGENTCORE_HARNESS_DETACHED_JOBS` | Optional `True` runs agent redact in a background worker so a Gradio page refresh does not cancel the job (default `False` = streaming) |
| `SAVE_OUTPUTS_TO_S3` | When `True`, Output-files deliverables from agentic runs are uploaded (streaming path and detached worker both) |
| `AGENTCORE_HARNESS_ARN` | Harness ARN (`arn:aws:bedrock-agentcore:<region>:<account>:harness/...`) |
| `AGENTCORE_HARNESS_S3_STAGING_PREFIX` | S3 prefix for per-page review bundles (presigned URLs for harness subagents); defaults to `s3://$S3_OUTPUTS_BUCKET/harness-staging/` |
| `AGENTCORE_HARNESS_ENABLE_PAGE_REVIEW` | `False` keeps review in the parent agent (no subagents / staging) |

On AWS, `python cdk/cdk_install.py --enable-agentcore-harness` creates the harness, its skill and IAM, and wires these variables into the main container. See [Option 3 in the AgentCore options guide](https://github.com/seanpedrick-case/doc_redaction/blob/main/agent-redact/agentcore/OPTIONS.md).

For llama.cpp + the agent UI together, see the compose examples at the top of [docker-compose_llama_agentic.yml](https://github.com/seanpedrick-case/doc_redaction/blob/main/docker-compose_llama_agentic.yml). Layout of the agent tree: [agent-redact/README.md](https://github.com/seanpedrick-case/doc_redaction/blob/main/agent-redact/README.md). LLM providers, env vars, and Gradio usage: [agent-redact/pi/agent/README.md](https://github.com/seanpedrick-case/doc_redaction/blob/main/agent-redact/pi/agent/README.md).

### Command line interface

For example CLI commands, please refer to [this guide](https://seanpedrick-case.github.io/doc_redaction/src/user_guide.html#command-line-interface-cli) or the examples in [cli_redact.py](https://github.com/seanpedrick-case/doc_redaction/blob/main/cli_redact.py#L321)

If you installed from **PyPI**, use the installed console script:

```bash
cli_redact --help
```

From a **repository checkout**, you can also run:

```bash
python cli_redact.py --help
```

### Python package commands

For Python examples in using the Python package, please see [Python Package usage (Python)](https://seanpedrick-case.github.io/doc_redaction/src/python_package_usage.html).

---


### ⚙️ Configuration (Optional)

You can customise the application's behavior by creating a configuration file. This allows you to change settings without modifying the source code, such as enabling AWS features, changing logging behavior, or pointing to local Tesseract/Poppler installations. A full overview of all the potential settings you can modify in the app_config.env file can be seen in tools/config.py, with explanation on the documentation website for [the github repo](https://seanpedrick-case.github.io/doc_redaction/)

To get started:
1.  Copy `config/app_config.env.example` to `config/app_config.env`.
2.  Modify the values in `config/app_config.env` to suit your needs. The application will automatically load these settings on startup.

If you do not create this file, the application will run with default settings.

#### Configuration Breakdown

Here is an overview of the most important settings, separated by whether they are for local use or require AWS.

---

#### **Local & General Settings (No AWS Required)**

These settings are useful for all users, regardless of whether you are using AWS.

*   `TESSERACT_FOLDER` / `POPPLER_FOLDER`
    *   Use these if you installed Tesseract or Poppler to a custom location on **Windows** and did not add them to the system PATH.
    *   Provide the path to the respective installation folders (for Poppler, point to the `bin` sub-directory).
    *   **Examples:** `POPPLER_FOLDER=C:/Program Files/poppler-24.02.0/bin/` `TESSERACT_FOLDER=tesseract/`

*   `TESSERACT_DATA_FOLDER`
    *   If Tesseract runs but you see an error like `Error opening data file ./eng.traineddata` or `Tesseract couldn't load any languages`, this is usually because it can't find the `tessdata/` language files.
    *   Set this to the folder that contains `eng.traineddata` (typically a `tessdata` directory).
    *   **Examples (Windows):** `TESSERACT_DATA_FOLDER=C:/Program Files/Tesseract-OCR/tessdata`

*   `SHOW_LANGUAGE_SELECTION=True`
    *   Set to `True` to display a language selection dropdown in the UI for OCR processing.

*   `DEFAULT_LOCAL_OCR_MODEL=tesseract`"
    *   Choose the backend for local OCR. Options are `tesseract`, `paddle`, or `hybrid`. "Tesseract" is the default, and is recommended. "hybrid-paddle" is a combination of the two - first pass through the redactions will be done with Tesseract, and then a second pass will be done with PaddleOCR on words with low confidence. "paddle" will only return whole line text extraction, and so will only work for OCR, not redaction. 

*   `SESSION_OUTPUT_FOLDER=False`
    *   If `True`, redacted files will be saved in unique subfolders within the `output/` directory for each session.

*   `DISPLAY_FILE_NAMES_IN_LOGS=False`
    *   For privacy, file names are not recorded in usage logs by default. Set to `True` to include them.

---

#### **AWS-Specific Settings**

These settings are only relevant if you intend to use AWS services like Textract for OCR and Comprehend for PII detection.

*   `RUN_AWS_FUNCTIONS=True`
    *   **This is the master switch.** You must set this to `True` to enable any AWS functionality. If it is `False`, all other AWS settings will be ignored.

*   **UI Options:**
    *   `SHOW_AWS_TEXT_EXTRACTION_OPTIONS=True`: Adds "AWS Textract" as an option in the text extraction dropdown.
    *   `SHOW_AWS_PII_DETECTION_OPTIONS=True`: Adds "AWS Comprehend" as an option in the PII detection dropdown.

*   **Core AWS Configuration:**
    *   `AWS_REGION=example-region`: Set your AWS region (e.g., `us-east-1`).
    *   `DOCUMENT_REDACTION_BUCKET=example-bucket`: The name of the S3 bucket the application will use for temporary file storage and processing.

*   **AWS Logging:**
    *   `SAVE_LOGS_TO_DYNAMODB=True`: If enabled, usage and feedback logs will be saved to DynamoDB tables.
    *   `ACCESS_LOG_DYNAMODB_TABLE_NAME`, `USAGE_LOG_DYNAMODB_TABLE_NAME`, etc.: Specify the names of your DynamoDB tables for logging.

*   **Advanced AWS Textract Features:**
    *   `SHOW_WHOLE_DOCUMENT_TEXTRACT_CALL_OPTIONS=True`: Enables UI components for large-scale, asynchronous document processing via Textract.
    *   `TEXTRACT_WHOLE_DOCUMENT_ANALYSIS_BUCKET=example-bucket-output`: A separate S3 bucket for the final output of asynchronous Textract jobs.
    *   `LOAD_PREVIOUS_TEXTRACT_JOBS_S3=True`: If enabled, the app will try to load the status of previously submitted asynchronous jobs from S3.

*   **Cost Tracking (for internal accounting):**
    *   `SHOW_COSTS=True`: Displays an estimated cost for AWS operations. Can be enabled even if AWS functions are off.
    *   `GET_COST_CODES=True`: Enables a dropdown for users to select a cost code before running a job.
    *   `COST_CODES_PATH=config/cost_codes.csv`: The local path to a CSV file containing your cost codes.
    *   `ENFORCE_COST_CODES=True`: Makes selecting a cost code mandatory before starting a redaction.

Now you have the app installed, please refer to the [User Guide](https://seanpedrick-case.github.io/doc_redaction/src/user_guide.html) for more information on how to use it for basic and advanced redaction.

## For agents (API quickstart)

If you are an LLM/agent interacting with this app over HTTP (e.g. Hugging Face Spaces), **do not guess inputs** from the UI. Use the Gradio schema as the source of truth:

- **Discover schema**: `GET /gradio_api/info`
- **Upload files**: `POST /gradio_api/upload` (multipart field `files`) → returns server-internal paths like `/tmp/gradio_tmp/...`
- **Call**: `POST /gradio_api/call/{api_name}` with body `{"data":[...]}` (argument order must match `/gradio_api/info`)
- **Poll**: `GET /gradio_api/call/{api_name}/{event_id}` until complete
- **Download outputs**: `GET /gradio_api/file={path}` (note: some deployments return 403 without session cookies)

### Choose the correct route (prefer short `gr.api` endpoints)

Fetch `/gradio_api/info` and then prefer the simplest route that exists:

- **Apply edited review CSV to a PDF**: `/review_apply`
- **Redact a PDF/image document**: `/doc_redact` — optional `handwrite_signature_checkbox` for AWS Textract (e.g. `Extract handwriting`, `Extract signatures`)
- **Summarise a PDF**: `/pdf_summarise`
- **Redact tabular files (CSV/XLSX/Parquet/DOCX)**: `/tabular_redact`

If those endpoints are not present in your deployment, fall back to the long UI-chained routes (`/apply_review_redactions`, `/redact_data`, etc.) and build `data[]` strictly from `/gradio_api/info`.

### Common gotchas

- **Arity errors** (`needed: N, got: M`) mean you called a session-heavy UI handler with the wrong `data[]`. Prefer the short endpoints above.
- **`handle_file()` gotcha** (for `gradio_client` users): do **not** wrap server-internal upload paths (e.g. `/tmp/gradio_tmp/...`) with `handle_file()`. Pass them as plain strings.
- **Container-only outputs**: outputs may be written to container paths (e.g. `/home/user/app/output/`). Plan to download via `file=...` or use a mounted output directory in Docker.

### Optional: MCP server

If you want external agents to call this app reliably without re-implementing Gradio upload/call/poll/download details, consider an **MCP server** that wraps the main tasks (`redact_document`, `apply_review_redactions`, `redact_tabular`, `summarise_document`) behind a small tool interface. See the [relevant documentation](https://github.com/seanpedrick-case/doc_redaction/blob/main/mcp_doc_redaction/README.md).

**Use as a library:** After installing from [PyPI](https://pypi.org/project/doc-redaction/) (`pip install doc_redaction`), you can call the same workflows as the Gradio `api_name` routes from Python. See the documentation: [Python Package usage (Python)](https://seanpedrick-case.github.io/doc_redaction/src/python_package_usage.html).
    
To extract text from documents, the 'Local' options are PikePDF for PDFs with selectable text, and OCR with Tesseract. Use AWS Textract to extract more complex elements e.g. handwriting, signatures, or unclear text. PaddleOCR and VLM support is also provided (see the installation instructions below). 

For PII identification, 'Local' (based on spaCy) gives good results if you are looking for common names or terms, or a custom list of terms to redact (see Redaction settings).  AWS Comprehend gives better results at a small cost. A 'GLiNER (local)' option (zero-shot NER, enabled via `SHOW_GLINER_PII_OPTIONS=True` and the `gliner` extra — see *Install extras* above) is also available: set `GLINER_MODEL_NAME` (e.g. `urchade/gliner_multi-v2.1` for multilingual, or `nvidia/gliner-PII` for English PII/PHI fine-tuned, NVIDIA Open Model License) and optionally `GLINER_DEVICE`, `GLINER_SCORE_THRESHOLD`, `GLINER_BATCH_SIZE`, `GLINER_MAX_WORDS_PER_CHUNK`, and `GLINER_LABEL_MAP` to customise entity labels. GLiNER runs fully locally and uses its own entity list based on the AWS Comprehend entity list (`FULL_GLINER_ENTITY_LIST` / `CHOSEN_GLINER_ENTITIES`, more literally descriptive labels such as NAME, EMAIL, PHONE, UK_NATIONAL_INSURANCE_NUMBER). Regex/rule-based and word-list entities (`GLINER_DETERMINISTIC_ENTITIES`, default TITLES, STREETNAME, UKPOSTCODE, CUSTOM, CUSTOM_FUZZY) are still detected by the deterministic spaCy recognizers rather than the NER model when GLiNER is selected.

Additional options on the 'Redaction settings' include, the type of information to redact (e.g. people, places), custom terms to include/ exclude from redaction, fuzzy matching, language settings, and whole page redaction. After redaction is complete, you can view and modify suggested redactions on the 'Review redactions' tab to quickly create a final redacted document.

NOTE: The app is not 100% accurate, and it will miss some personal information. It is essential that all outputs are reviewed **by a human** before using the final outputs.