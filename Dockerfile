FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md openenv.yaml requirements.txt ./
COPY opsdesk_openenv ./opsdesk_openenv
COPY baseline_inference.py ./baseline_inference.py
COPY inference.py ./inference.py
COPY app.py ./app.py

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir .

EXPOSE 7860

CMD ["python", "app.py"]
