FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY gateway ./gateway
COPY config.yaml .

RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser
ENV USAGE_DB=/data/usage.db
VOLUME /data

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn gateway.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
