FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY backend /app/backend
COPY experiments /app/experiments
ENV PYTHONPATH=/app/backend
ENV DATA_DIR=/app/data
WORKDIR /app/backend

EXPOSE 8000
CMD ["uvicorn", "autoace.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
