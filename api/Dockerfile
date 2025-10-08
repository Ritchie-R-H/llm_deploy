FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -U pip && pip install -r requirements.txt
COPY main.py /app/main.py
EXPOSE 8080
ENV LMDEPLOY_BASE="http://llm:8000/v1" \
    LMDEPLOY_MODEL="mylora" \
    MAX_TOKENS=512 TEMP=0.5 TOP_P=0.9
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
