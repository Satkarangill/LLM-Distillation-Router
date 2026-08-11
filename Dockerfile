# Minimal, CPU-only image for the FastAPI serving layer.
# No GPU, no API key required — the offline student model trains itself
# on first request from the bundled sample data if no artifact is present.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY llm_distillation_router ./llm_distillation_router
COPY config ./config
COPY data ./data

EXPOSE 8000
ENV TEACHER_PROVIDER=offline

CMD ["uvicorn", "llm_distillation_router.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
