FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_RUN_DIR=/model
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
COPY pyproject.toml README.md constraints-verified-cpu.txt ./
COPY src ./src
RUN python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -c constraints-verified-cpu.txt '.[api]'
USER appuser
EXPOSE 8000
CMD ["uvicorn", "medical_ai.api:app", "--host", "0.0.0.0", "--port", "8000"]
