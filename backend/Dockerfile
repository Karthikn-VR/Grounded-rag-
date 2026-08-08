# Backend runtime image.
FROM python:3.14-slim

WORKDIR /app

# Build toolchain for wheels that compile from source (torch pulls in a few).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies (cached as their own layer so code changes are cheap).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code.
COPY app ./app

# Runtime data directories (chroma_db/ and data/ are mounted as volumes by
# docker-compose; the uploads subdir must exist at startup).
RUN mkdir -p /app/data/uploads

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
