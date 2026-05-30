# RAG Embedding Service

基于 BGE 模型的文本嵌入与重排序微服务，提供 OpenAI 兼容的 HTTP API。

## 特性

- **文本嵌入** — 使用 BGE Large ZH v1.5 模型将文本转换为 1024 维向量
- **文档重排序** — 使用 BGE Reranker Large（ONNX Runtime）对检索结果进行精排
- **OpenAI 兼容** — `/v1/embeddings` 接口格式兼容 OpenAI Embeddings API
- **Docker 部署** — 提供 Dockerfile，开箱即用

## 模型

| 功能 | 模型 | 推理引擎 | 维度 |
|------|------|----------|------|
| Embedding | BAAI/bge-large-zh-v1.5 | SentenceTransformers | 1024 |
| Reranker | BAAI/bge-reranker-large | ONNX Runtime | — |

### 模型下载

模型文件未纳入版本管理，需手动下载后放入项目根目录。

**HuggingFace（海外）**

| 模型 | 地址 |
|------|------|
| bge-large-zh-v1.5 | <https://huggingface.co/BAAI/bge-large-zh-v1.5> |
| bge-reranker-large | <https://huggingface.co/BAAI/bge-reranker-large> |

**BAAI 模型中心（国内可达）**

| 模型 | 地址 |
|------|------|
| bge-large-zh-v1.5 | <https://model.baai.ac.cn/models/bge-large-zh-v1.5> |
| bge-reranker-large | <https://model.baai.ac.cn/models/bge-reranker-large> |

下载后将模型目录放置于项目根目录即可：

```
rag-embedding/
├── bge-large-zh-v1.5/     # 放入此目录
└── bge-reranker-large/    # 放入此目录
```

> **注意：** reranker 模型需转换为 ONNX 格式才能被 `onnxruntime` 加载。可使用 `optimum-cli` 导出：
> ```bash
> pip install optimum[exporters]
> optimum-cli export onnx --model bge-reranker-large onnx/
> ```
> 导出的 `model.onnx` 和 `model.onnx_data` 放入 `bge-reranker-large/onnx/`。

## 环境要求

- Python >= 3.11
- pip

## 安装

```bash
git clone git@github.com:yanheng799/rag-embedding.git
cd rag-embedding

# 下载模型文件（见下方"模型下载"）
# ...

# 安装依赖
pip install .
```

## 启动服务

```bash
# 开发模式（热重载）
python -m src.app.main

# 或使用 entry point
serve
```

服务默认监听 `http://0.0.0.0:8001`。

## API

### 健康检查

```http
GET /health
```

**响应：**

```json
{ "status": "ok" }
```

### 文本嵌入

```http
POST /v1/embeddings
Content-Type: application/json

{
  "model": "bge-large-zh-v1.5",
  "input": "你好，世界"
}
```

支持单条或批量输入：

```json
{
  "model": "bge-large-zh-v1.5",
  "input": ["文本一", "文本二", "文本三"]
}
```

**响应：**

```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [0.012, -0.034, ...],
      "index": 0
    }
  ],
  "model": "bge-large-zh-v1.5",
  "usage": {
    "prompt_tokens": 4,
    "total_tokens": 4
  }
}
```

### 文档重排序

```http
POST /v1/rerank
Content-Type: application/json

{
  "model": "bge-reranker-large",
  "query": "什么是人工智能？",
  "documents": [
    "人工智能是计算机科学的一个分支...",
    "今天天气很好...",
    "AI 技术正在改变世界..."
  ],
  "top_n": 2,
  "return_documents": true
}
```

**参数：**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `model` | string | 否 | 默认 `bge-reranker-large` |
| `query` | string | 是 | 查询文本 |
| `documents` | string[] | 是 | 待排序文档列表（最多 100 条） |
| `top_n` | int | 否 | 返回前 N 条结果 |
| `return_documents` | bool | 否 | 是否在结果中返回文档原文 |

**响应：**

```json
{
  "id": "rerank-...",
  "results": [
    {
      "index": 2,
      "relevance_score": 0.92,
      "document": { "text": "AI 技术正在改变世界..." }
    },
    {
      "index": 0,
      "relevance_score": 0.87,
      "document": { "text": "人工智能是计算机科学的一个分支..." }
    }
  ],
  "model": "bge-reranker-large",
  "usage": {
    "prompt_tokens": 78,
    "total_tokens": 78
  }
}
```

## Docker 部署

```bash
# 构建镜像
docker build -t rag-embedding .

# 运行容器
docker run -p 8001:8001 rag-embedding
```

## 项目结构

```
├── src/app/
│   ├── __init__.py
│   ├── main.py          # FastAPI 应用入口，路由定义
│   ├── embedding.py     # 嵌入模型加载与编码
│   └── reranker.py      # 重排序模型加载与推理（ONNX）
├── bge-large-zh-v1.5/   # BGE 嵌入模型文件（需下载，gitignore）
├── bge-reranker-large/  # BGE 重排序模型文件（需下载，gitignore）
├── Dockerfile
├── pyproject.toml
└── .gitignore
```

## 许可证

本项目代码基于 MIT License。所使用的 BGE 模型来自 [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding)，可免费用于商业用途。
