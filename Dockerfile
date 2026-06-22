FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt && pip install gunicorn

COPY ml-engine/ ml-engine/
COPY backend/ backend/
COPY .env.example .env

EXPOSE 5000

ENV PYTHONPATH=/app/ml-engine
ENV MODEL_DIR=/app/saved_models
ENV DATA_DIR=/app/data

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "ml-engine.app:app"]