FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    MALLOC_ARENA_MAX=2

WORKDIR /app

COPY packages.txt ./
RUN apt-get update && \
    tr -d '\r' < packages.txt | xargs -r apt-get install -y --no-install-recommends && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app.py ./

EXPOSE 7860

CMD ["python", "app.py"]
