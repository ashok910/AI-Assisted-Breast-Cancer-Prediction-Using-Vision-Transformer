FROM python:3.11-slim

WORKDIR /app

# System packages needed by Pillow + uvicorn
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjpeg-dev zlib1g-dev libpng-dev curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for layer caching
COPY requirements.txt .
# CPU-only PyTorch wheel keeps image small.  Replace with the CUDA index
# URL from pytorch.org for GPU support.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Copy the project
COPY . /app

# Expose API port
EXPOSE 8000

# Optional checkpoint location override
ENV VITUNET_CHECKPOINT=/app/checkpoints/best.pt

# Healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
