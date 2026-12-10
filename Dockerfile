# this is a python image
FROM python:3.11-slim

# use uv for fast installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

COPY . .

# Ensure runtime directories are writable when running as non-root (e.g. UID 1000 on HF Spaces)
ENV HOME=/tmp
RUN mkdir -p /app/logs /app/data/uploads /app/qdrant_storage && \
    chmod -R 777 /app/logs /app/data /app/qdrant_storage

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
