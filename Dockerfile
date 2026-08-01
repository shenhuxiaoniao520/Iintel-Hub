# intel-hub 一体化镜像：Web 服务 + 定时调度共用
# 构建（国内网络建议带上镜像源）：
#   docker build --build-arg HF_ENDPOINT=https://hf-mirror.com -t intel-hub .
FROM python:3.12-slim

WORKDIR /app

# 依赖层：单独先装，利用 Docker 构建缓存（代码改动不触发重装）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 预下载 embedding 模型（约 2.2GB）到镜像内：
# 避免容器首次启动时现场下载，代价是镜像体积换启动确定性
ARG HF_ENDPOINT=""
ENV HF_ENDPOINT=${HF_ENDPOINT}
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('intfloat/multilingual-e5-large')"

COPY . .

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# 默认跑 Web 服务；调度器用 docker compose 里的 command 覆盖
CMD ["python", "-m", "intel_hub", "serve", "--host", "0.0.0.0", "--port", "8000"]
