# MH-DH Optimizer — Railway / container deploy
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY optimizer ./optimizer

# Railway / Render set PORT; default 8000 for local docker
CMD sh -c 'exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"'
