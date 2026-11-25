FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils tesseract-ocr libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[parsing,rerank,ui]"

EXPOSE 8000
CMD ["uvicorn", "docint.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
