FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data
COPY tests ./tests
COPY pyproject.toml ./pyproject.toml

EXPOSE 8000

CMD ["python3", "-m", "filter_cloth_query.server", "--host", "0.0.0.0", "--port", "8000"]
