FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/storage/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend
COPY pyproject.toml ./
# install dependencies first (layer cache), then the app
RUN pip install --upgrade pip \
    && python - <<'EOF'
import tomllib, subprocess, sys
p = tomllib.load(open("pyproject.toml", "rb"))["project"]
deps = p["dependencies"] + sum(p["optional-dependencies"].values(), [])
subprocess.check_call([sys.executable, "-m", "pip", "install", *deps])
EOF

COPY . .

EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
