# 🌱 Jiva — 智能开发者知识引擎

> **Ask your code, docs, and experience — in natural language.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-v0.2.x-FF6B6B)](https://www.langchain.com/)
[![Qwen](https://img.shields.io/badge/Model-Qwen--Max-0099CC)](https://qwen.ai/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-00C853)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Jiva**（梵语：जीव，意为“有知觉的生命”）是一个基于 **RAG（检索增强生成）** 的私有化智能问答系统，专为开发者打造。  
只需上传你的 **简历、项目文档、技术笔记或代码注释**，即可通过自然语言快速获取精准答案——让沉睡的知识库，拥有对话的能力。

> 💬 _“Notion 是静态的，Jiva 是会思考的。”_

## ✨ 核心功能

- ✅ **多格式文档支持**：PDF、Word、Markdown、TXT（自动解析）
- ✅ **中文优化检索**：采用 `BAAI/bge-large-zh-v1.5` + `bge-reranker`，召回准确率提升 40%+
- ✅ **上下文记忆**：支持多轮对话（如：“刚才提到的那个类怎么用？”）
- ✅ **双模型模式**：
  - **云端模式**：调用通义千问 `qwen-max` API（高精度）
  - **本地模式**：集成 Ollama 运行 `qwen:1.8b`（完全离线，保护隐私）
- ✅ **一键部署**：
  - Web API（FastAPI）
  - 可视化聊天界面（Gradio）
  - Docker 容器化支持

## 🛠 技术栈

| 模块 | 技术 |
|------|------|
| **核心框架** | LangChain, LangChain Community |
| **嵌入模型** | BAAI/bge-large-zh-v1.5 |
| **重排模型** | BAAI/bge-reranker-base（可选） |
| **大语言模型** | 通义千问（API） / Qwen-1.8B（本地 via Ollama） |
| **向量数据库** | Chroma（轻量级） |
| **后端服务** | FastAPI + Uvicorn |
| **前端界面** | Gradio |
| **部署** | Docker, Nginx |
| **文档解析** | Unstructured, PyPDFLoader |

## 🚀 快速开始

### 前置要求
- Python 3.10+
- [Ollama](https://ollama.com/)（仅本地模式需要）
- [Poppler](https://github.com/oschwartz10612/poppler-windows/releases)（Windows 解析 PDF 必装）

### 1. 克隆项目
```bash
git clone https://github.com/yourname/jiva.git
cd jiva
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置环境
复制 .env.example 为 .env：
```bash
cp .env.example .env
```

根据需求选择一种模式：

#### 🔹 云端模式（推荐新手）
1. 访问 阿里云百炼平台
2. 获取 DASHSCOPE_API_KEY
3. 在 .env 中填写：
```env
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxx
USE_LOCAL_MODEL=false
```

#### 🔹 本地模式（完全离线）
1. 安装 Ollama：`ollama run qwen:1.8b`
2. 在 .env 中设置：
```env
USE_LOCAL_MODEL=true
```

### 4. 准备文档
将你的技术资料放入 ./docs 目录：
```bash
mkdir docs
# 放入 resume.pdf, project.md, notes.txt 等
```

### 5. 向量化文档
```bash
python ingest.py
```

### 6. 启动服务

#### 方式一：Web API（适合集成）
```bash
uvicorn app:app --reload --port 8000
```
访问：
http://localhost:8000/ask?q=我的核心技术栈是什么？

#### 方式二：可视化聊天界面（适合演示）
```bash
python ui_gradio.py
```
访问：
http://localhost:7860

## 📂 项目结构

```text
jiva/
├── app.py               # FastAPI 服务入口
├── ui_gradio.py         # Gradio 聊天界面
├── rag_engine.py        # RAG 核心逻辑
├── ingest.py            # 文档加载与向量化
├── docs/                # ← 放你的文档（PDF/MD/TXT）
├── chroma_db/           # 自动生成的向量库
├── .env                 # 环境变量配置
├── requirements.txt
└── README.md
```