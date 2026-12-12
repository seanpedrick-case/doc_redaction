# Stage 1: Build dependencies and download models
FROM public.ecr.aws/docker/library/python:3.13.18-slim-trixie AS builder

# Install system dependencies
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        g++ \
        make \
        cmake \
        unzip \
        libcurl4-openssl-dev \
        git \
    && pip install --upgrade pip \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY requirements_lightweight.txt .

RUN pip install --verbose --no-cache-dir --target=/install -r requirements_lightweight.txt && rm requirements_lightweight.txt

ARG INSTALL_GRADIO_MCP=False
ENV INSTALL_GRADIO_MCP=${INSTALL_GRADIO_MCP}

RUN if [ "$INSTALL_GRADIO_MCP" = "True" ]; then \
    pip install --verbose --no-cache-dir --force-reinstall --target=/install "gradio[mcp]>=6.33.0,<7"; \
fi

# Optionally install PaddleOCR if the INSTALL_PADDLEOCR environment variable is set to True. Note that GPU-enabled PaddleOCR is unlikely to work in the same environment as a GPU-enabled version of PyTorch, so it is recommended to install PaddleOCR as a CPU-only version if you want to use GPU-enabled PyTorch.

ARG INSTALL_PADDLEOCR=False
ENV INSTALL_PADDLEOCR=${INSTALL_PADDLEOCR}

ARG PADDLE_GPU_ENABLED=False
ENV PADDLE_GPU_ENABLED=${PADDLE_GPU_ENABLED}

# PP-OCRv6 uses engine=transformers, so torch/torchvision/transformers are required for both
# CPU and GPU Paddle paths. Keep torch/torchvision pins as a matching pair (2.14.1 <-> 0.29.1).
# Installing them in separate --target passes with mismatched upper bounds previously left
# torch 2.14.1 + torchvision 0.28.0, which breaks AutoImageProcessor (torchvision::nms).
RUN if [ "$INSTALL_PADDLEOCR" = "True" ] && [ "$PADDLE_GPU_ENABLED" = "False" ]; then \
    pip install --verbose --no-cache-dir --target=/install "paddlepaddle>=3.3.1,<4" && \
    pip install --verbose --no-cache-dir --target=/install "paddleocr>=3.7.0,<4" && \
    pip install --verbose --no-cache-dir --target=/install \
        "torch==2.14.1+cpu" \
        "torchvision==0.29.1+cpu" \
        "transformers>=5.19.0,<6" \
        --extra-index-url https://download.pytorch.org/whl/cpu; \
elif [ "$INSTALL_PADDLEOCR" = "True" ] && [ "$PADDLE_GPU_ENABLED" = "True" ]; then \
    pip install --verbose --no-cache-dir --target=/install "paddlepaddle>=3.3.1,<4" && \
    pip install --verbose --no-cache-dir --target=/install "paddleocr>=3.7.0,<4" && \
    pip install --verbose --no-cache-dir --target=/install \
        "torch==2.14.1" \
        "torchvision==0.29.1" \
        --index-url https://download.pytorch.org/whl/cu130 && \
    pip install --verbose --no-cache-dir --target=/install "transformers>=5.19.0,<6"; \
fi

ARG INSTALL_VLM=False
ENV INSTALL_VLM=${INSTALL_VLM}

ARG TORCH_GPU_ENABLED=False
ENV TORCH_GPU_ENABLED=${TORCH_GPU_ENABLED}

# Optionally install VLM/LLM packages if the INSTALL_VLM environment variable is set to True.
# GPU + VLM does not install flash-attn (no official cp313 + cu130/torch wheel); see tools/inference_attention.py (sdpa fallback).
# Pin torchvision to the matching torch release (0.29.1 with 2.14.1) in one install command.
RUN if [ "$INSTALL_VLM" = "True" ] && [ "$TORCH_GPU_ENABLED" = "False" ]; then \
    pip install --verbose --no-cache-dir --target=/install \
    "torch==2.14.1+cpu" \
    "torchvision==0.29.1+cpu" \
    "transformers>=5.19.0,<6" \
    "accelerate>=1.15.0,<2" \
    "bitsandbytes>=0.50.2,<1" \
    "sentencepiece>=0.2.2,<1" \
    "tiktoken>=0.11.0,<1" \
    "xgrammar>=0.1.0,<1" \
    --extra-index-url https://download.pytorch.org/whl/cpu; \
elif [ "$INSTALL_VLM" = "True" ] && [ "$TORCH_GPU_ENABLED" = "True" ]; then \
    pip install --verbose --no-cache-dir --target=/install \
        "torch==2.14.1" \
        "torchvision==0.29.1" \
        --index-url https://download.pytorch.org/whl/cu130 && \
    pip install --verbose --no-cache-dir --target=/install \
        "transformers>=5.19.0,<6" \
        "accelerate>=1.15.0,<2" \
        "bitsandbytes>=0.50.2,<1" \
        "sentencepiece>=0.2.2,<1" \
        "tiktoken>=0.11.0,<1" \
        "xgrammar>=0.1.0,<1" && \
    pip install --verbose --no-cache-dir --target=/install "optimum>=2.3.0,<3"; \
fi

# Optionally install the GLiNER zero-shot PII detection package (SHOW_GLINER_PII_OPTIONS=True).
ARG INSTALL_GLINER=False
ENV INSTALL_GLINER=${INSTALL_GLINER}

RUN if [ "$INSTALL_GLINER" = "True" ] || [ "$INSTALL_GLINER" = "true" ] || [ "$INSTALL_GLINER" = "1" ]; then \
    pip install --verbose --no-cache-dir --target=/install "gliner>=0.2.21,<1"; \
fi

# ===================================================================
# Stage 2: A common base for both Lambda and Gradio
# ===================================================================
FROM public.ecr.aws/docker/library/python:3.13.18-slim-trixie AS base

# MUST re-declare ARGs in every stage where they are used in RUN commands
ARG TORCH_GPU_ENABLED=False
ARG PADDLE_GPU_ENABLED=False

ENV TORCH_GPU_ENABLED=${TORCH_GPU_ENABLED}
ENV PADDLE_GPU_ENABLED=${PADDLE_GPU_ENABLED}

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    poppler-utils \
    libgl1 \
    libglib2.0-0 && \
    if [ "$TORCH_GPU_ENABLED" = "True" ] || [ "$PADDLE_GPU_ENABLED" = "True" ]; then \
        apt-get install -y --no-install-recommends libgomp1; \
    fi && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ENV APP_HOME=/home/user

# Set env variables for Gradio & other apps
ENV GRADIO_TEMP_DIR=/tmp/gradio_tmp/ \
    MPLCONFIGDIR=/tmp/matplotlib_cache/ \
    GRADIO_OUTPUT_FOLDER=$APP_HOME/app/output/ \
    GRADIO_INPUT_FOLDER=$APP_HOME/app/input/ \
    FEEDBACK_LOGS_FOLDER=$APP_HOME/app/feedback/ \
    ACCESS_LOGS_FOLDER=$APP_HOME/app/logs/ \
    USAGE_LOGS_FOLDER=$APP_HOME/app/usage/ \
    CONFIG_FOLDER=$APP_HOME/app/config/ \
    XDG_CACHE_HOME=/tmp/xdg_cache/user_1000 \
    TESSERACT_DATA_FOLDER=/usr/share/tessdata \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    PATH=$APP_HOME/.local/bin:$PATH \
    PYTHONPATH=$APP_HOME/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GRADIO_ALLOW_FLAGGING=never \
    GRADIO_NUM_PORTS=1 \    
    GRADIO_ANALYTICS_ENABLED=False

# Copy Python packages from the builder stage
COPY --from=builder /install /usr/local/lib/python3.13/site-packages/
COPY --from=builder /install/bin /usr/local/bin/

# Reinstall protobuf into the final site-packages. Builder uses multiple `pip install --target=/install`
# passes; that can break the `google` namespace so `google.protobuf` is missing and Paddle fails at import
# (dist-info remains while google/protobuf is overwritten by other google-* packages).
RUN pip install --no-cache-dir --force-reinstall "protobuf"

# English pipeline is not a normal PyPI dependency; bundle it in the image so runtime works offline.
# Placed before COPY app code so application changes do not invalidate this layer.
RUN python -m spacy download en_core_web_lg

# Copy your application code and entrypoint
COPY . ${APP_HOME}/app
COPY entrypoint.sh ${APP_HOME}/app/entrypoint.sh
# Fix line endings and set execute permissions
RUN sed -i 's/\r$//' ${APP_HOME}/app/entrypoint.sh \
    && chmod +x ${APP_HOME}/app/entrypoint.sh

WORKDIR ${APP_HOME}/app

# ===================================================================
# FINAL Stage 3: The Lambda Image (runs as root for simplicity)
# ===================================================================
FROM base AS lambda
# Set runtime ENV for Lambda mode
ENV APP_MODE=lambda
ENTRYPOINT ["/home/user/app/entrypoint.sh"]
CMD ["lambda_entrypoint.lambda_handler"]

# ===================================================================
# FINAL Stage 4: The Gradio Image (runs as a secure, non-root user)
# ===================================================================
FROM base AS gradio
# Set runtime ENV for Gradio mode
ENV APP_MODE=gradio

# Create non-root user
RUN useradd -m -u 1000 user

# Create the base application directory and set its ownership
RUN mkdir -p ${APP_HOME}/app && chown user:user ${APP_HOME}/app

# Create required sub-folders within the app directory and set their permissions
# This ensures these specific directories are owned by 'user'
RUN mkdir -p \
    ${APP_HOME}/app/output \
    ${APP_HOME}/app/input \
    ${APP_HOME}/app/logs \
    ${APP_HOME}/app/usage \
    ${APP_HOME}/app/feedback \
    ${APP_HOME}/app/config \
    && chown user:user \
    ${APP_HOME}/app/output \
    ${APP_HOME}/app/input \
    ${APP_HOME}/app/logs \
    ${APP_HOME}/app/usage \
    ${APP_HOME}/app/feedback \
    ${APP_HOME}/app/config \
    && chmod 755 \
    ${APP_HOME}/app/output \
    ${APP_HOME}/app/input \
    ${APP_HOME}/app/logs \
    ${APP_HOME}/app/usage \
    ${APP_HOME}/app/feedback \
    ${APP_HOME}/app/config 

# Now handle the /tmp and /var/tmp directories and their subdirectories, paddle, spacy, tessdata
RUN mkdir -p /tmp/gradio_tmp /tmp/tld /tmp/matplotlib_cache /tmp /var/tmp ${XDG_CACHE_HOME} \
    && chown user:user /tmp /var/tmp /tmp/gradio_tmp /tmp/tld /tmp/matplotlib_cache ${XDG_CACHE_HOME} \
    && chmod 1777 /tmp /var/tmp /tmp/gradio_tmp /tmp/tld /tmp/matplotlib_cache \
    && chmod 700 ${XDG_CACHE_HOME} \
    && mkdir -p ${APP_HOME}/.paddlex \
    && chown user:user ${APP_HOME}/.paddlex \
    && chmod 755 ${APP_HOME}/.paddlex \
    && mkdir -p ${APP_HOME}/.local/share/spacy/data \
    && chown user:user ${APP_HOME}/.local/share/spacy/data \
    && chmod 755 ${APP_HOME}/.local/share/spacy/data \
    && mkdir -p /usr/share/tessdata \
    && chown user:user /usr/share/tessdata \
    && chmod 755 /usr/share/tessdata

# Fix apply user ownership to all files in the home directory
RUN chown -R user:user /home/user

# Optional main-app post-run eval (DeepEval / APP_EVAL_ENABLED). Compose: INSTALL_APP_EVAL=1 ... --build
ARG INSTALL_APP_EVAL=0
RUN if [ "$INSTALL_APP_EVAL" = "1" ] || [ "$INSTALL_APP_EVAL" = "true" ] || [ "$INSTALL_APP_EVAL" = "True" ]; then \
      pip install --no-cache-dir -r ${APP_HOME}/app/agent-redact/requirements_agent_eval.txt; \
    fi
ENV APP_INSTALL_EVAL_DEPS=${INSTALL_APP_EVAL}

# Set permissions for Python executable
RUN chmod 755 /usr/local/bin/python

# Declare volumes (NOTE: runtime mounts will override permissions — handle with care)
VOLUME ["/tmp/matplotlib_cache"]
VOLUME ["/tmp/gradio_tmp"]
VOLUME ["/tmp/tld"]
VOLUME ["/home/user/app/output"]
VOLUME ["/home/user/app/input"]
VOLUME ["/home/user/app/logs"]
VOLUME ["/home/user/app/usage"]
VOLUME ["/home/user/app/feedback"]
VOLUME ["/home/user/app/config"]
VOLUME ["/home/user/.paddlex"]
VOLUME ["/home/user/.local/share/spacy/data"]
VOLUME ["/usr/share/tessdata"]
VOLUME ["/tmp"]
VOLUME ["/var/tmp"]

USER user

EXPOSE $GRADIO_SERVER_PORT

ENTRYPOINT ["/home/user/app/entrypoint.sh"]
CMD ["python", "app.py"]