FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY storage ./storage

RUN mkdir -p storage/uploads storage/indexes storage/profiles

EXPOSE 8005

CMD ["sh", "-c", "uvicorn app.main:app --host ${SOVRA_DOCUMENT_HOST:-0.0.0.0} --port ${SOVRA_DOCUMENT_PORT:-8005}"]
