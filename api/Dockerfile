# api/Dockerfile
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

# 先装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再拷贝应用代码（把整个 api 目录内容都带上）
# 注意：docker-compose.yml 里 api.service 的 build.context 应该是 ./api
COPY . .

# 确保目录存在（首次构建时没有也会创建）
RUN mkdir -p /app/knowledge /app/li_storage

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
