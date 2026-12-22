# The shopping assistant in one container: Streamlit, which starts the MCP server itself.
# compose.yaml runs the same image as separate services, with Qdrant as a server.
#
#   docker build -t shopping-assistant .
#   docker run --rm -p 127.0.0.1:8501:8501 -v "${PWD}/.env:/app/.env:ro" -v "${PWD}/data:/app/data" -v assistant-models:/models shopping-assistant
#
# Then open http://localhost:8501. Not in the image, on purpose:
#   - secrets: .env is mounted read-only and read by python-dotenv, as outside Docker. (--env-file would
#     keep the quotes around quoted values, and Mistral then rejects the key.)
#   - data/: the Qdrant index, built by notebook Sections 1-3 and mounted. Embedded Qdrant allows one
#     process at a time, so stop the local MCP server, app and notebook first;
#   - model weights: downloaded on first use and kept in the assistant-models volume.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/huggingface \
    FASTEMBED_CACHE_PATH=/models/fastembed

WORKDIR /app

# Dependencies before the code: Docker caches each step, so a code change doesn't reinstall them.
# The lock pins every package; CPU-only torch comes from PyTorch's own index.
COPY requirements.lock .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock

COPY app.py mcp_server.py ./
COPY src/ src/
COPY scripts/ scripts/

# Don't run as root. The app writes to logs/, data/ and /models.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p logs data /models \
    && chown app:app logs data /models
USER app

EXPOSE 8501

# Streamlit is up. (The MCP server and the models load on the first visit.)
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

# 0.0.0.0: listen on the container's network interface, or the published port reaches nothing.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
