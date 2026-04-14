FROM python:3.10.0-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libc-dev \
    && rm -rf /var/lib/apt/lists/*

# Environment variables to improve Python behavior in Docker
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH="/app"

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install flask==3.0.3 kfp==2.12.1 kfp-server-api==2.4.0 kfp-pipeline-spec==0.6.0

# Copy only the necessary application files
COPY data/ /app/data/
COPY models/ /app/models/
COPY pipeline/ /app/pipeline/
COPY kubeflow_pipeline.py /app/
COPY server.py /app/

RUN chmod +x /app/pipeline/*.py /app/kubeflow_pipeline.py

EXPOSE 8080

# Serve recommendations via the Flask API
CMD ["python", "server.py"]