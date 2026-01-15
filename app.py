# app.py
from fastapi import FastAPI, HTTPException
from rag_engine import RAGEngine
import os

app = FastAPI(title="Jiva - Developer Knowledge Engine")

# 初始化引擎（默认使用 API 模式）
USE_LOCAL = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"
engine = RAGEngine(use_local_model=USE_LOCAL)

@app.get("/ask")
async def ask_question(q: str):
    if not q.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        result = engine.ask(q)
        return {
            "query": q,
            "answer": result["answer"],
            "sources": list(set(result["sources"]))  # 去重
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI 服务错误: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "ok", "model": "qwen-1.8b" if USE_LOCAL else "qwen-max"}