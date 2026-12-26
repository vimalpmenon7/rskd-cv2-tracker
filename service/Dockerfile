FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MODEL_DIR=/app/models JOBS_DIR=/app/jobs

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The weights are baked into the image, so the running service needs no internet.
COPY detector detector
RUN python -m detector.model_loader

COPY tracker tracker
COPY service service

RUN useradd --system app && mkdir -p jobs && chown app jobs models
USER app
EXPOSE 8000
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
