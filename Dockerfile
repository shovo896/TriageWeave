FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/var/data/huggingface \
    DB_PATH=/var/data/triage.db \
    CONTINUAL_DIR=/var/data/continual

WORKDIR /app
COPY requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' && \
    pip install -r requirements.txt

COPY app ./app
COPY web ./web

EXPOSE 10000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
