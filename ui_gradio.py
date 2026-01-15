# ui_gradio.py
import gradio as gr
from rag_engine import RAGEngine
import os

# 初始化引擎（根据 .env 决定是否用本地模型）
USE_LOCAL = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"
engine = RAGEngine(use_local_model=USE_LOCAL)

def chat(message, history):
    result = engine.ask(message)
    answer = result["answer"]
    sources = "\n".join([f"📄 {os.path.basename(s)}" for s in set(result["sources"])])
    return f"{answer}\n\n---\n来源:\n{sources}"

gr.ChatInterface(
    chat,
    title="🧠 Jiva - 智能开发者知识引擎",
    description="上传你的技术文档/简历，用自然语言提问！",
    examples=[
        ["我的核心技能有哪些？"],
        ["项目中用了哪些技术栈？"],
        ["请总结我的工作经历"]
    ]
).launch(server_name="0.0.0.0", server_port=7860)