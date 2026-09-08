# Backend image used by mlflow, trainer and FastAPI services
FROM python:3.10-slim

# Install system deps required by H2O and curl (for healthchecks)
# Note: python:3.10-slim (Debian Trixie) no longer ships openjdk-17;
# openjdk-21 is the available replacement and works with H2O.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    openjdk-21-jre-headless \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for layer caching
COPY requirements-backend.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Default command (overridden by docker-compose)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
