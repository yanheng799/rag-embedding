FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir .

# 模型文件不打包进镜像，启动时通过卷挂载到 /models
ENV EMBEDDING_MODEL_PATH=/models/bge-large-zh-v1.5
ENV RERANKER_MODEL_PATH=/models/bge-reranker-large
VOLUME ["/models"]

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
