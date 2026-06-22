FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ml-engine/ ml-engine/
COPY data/ data/
COPY saved_models/ saved_models/

EXPOSE 5000

ENV PYTHONPATH=/app/ml-engine
ENV MODEL_DIR=/app/saved_models
ENV DATA_DIR=/app/data

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/health', timeout=3)"

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "ml-engine.app:app"]
