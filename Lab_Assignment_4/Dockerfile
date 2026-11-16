# Stage 1: base - Python plus the packages we need to run
FROM python:3.12.16-slim AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=100 PIP_RETRIES=5
# Copy requirements first so Docker can reuse this layer when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: test - adds pytest and runs the tests. Build fails if a test fails.
FROM base AS test
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY src/ src/
COPY tests/ tests/
RUN python -m pytest -q

# Stage 3: runtime - small final image, no pytest, no tests
FROM base AS runtime
COPY src/ src/
RUN useradd --create-home appuser && mkdir /output && chown appuser /output
USER appuser
ENV OUTPUT_DIR=/output
VOLUME /output
# Anything after the image name in `docker run` is passed to train.py
ENTRYPOINT ["python", "-m", "src.train"]
