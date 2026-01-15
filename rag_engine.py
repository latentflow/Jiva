# rag_engine.py
import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_community.llms import Tongyi
from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate

load_dotenv()
os.environ["ANONYMIZED_TELEMETRY"] = "false"

class RAGEngine:
    def __init__(self, use_local_model=False):
        # 加载向量库
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-large-zh-v1.5"
        )
        self.vectorstore = Chroma(
            persist_directory="./chroma_db",
            embedding_function=self.embeddings
        )
        
        # 选择大模型
        if use_local_model:
            self.llm = ChatOllama(model="qwen:1.8b", temperature=0.1)
        else:
            api_key = os.getenv("DASHSCOPE_API_KEY")
            if not api_key:
                raise ValueError("请在 .env 中设置 DASHSCOPE_API_KEY")
            self.llm = Tongyi(
                model_name="qwen-max",
                dashscope_api_key=api_key,
                temperature=0.1
            )
        
        # 定义强约束的 Prompt 模板
        prompt_template = """你是一个专业的文档问答助手，严格按照以下规则回答问题：

1. **信息来源约束**：
   - 只能使用提供的参考文档中的信息回答问题
   - 不得使用文档中未提及的外部知识
   - 如果文档中没有相关信息，明确说明"根据提供的文档，无法回答该问题"

2. **回答质量要求**：
   - 回答必须准确、完整，直接针对问题
   - 使用专业、正式的语言
   - 保持逻辑清晰，层次分明
   - 对于技术问题，提供具体、可操作的答案

3. **引用规范**：
   - 当引用文档中的具体信息时，明确指出信息来源
   - 保持引用的准确性，不歪曲原文意思

4. **处理原则**：
   - 优先使用最新的文档信息
   - 对于有冲突的信息，全部列出并说明差异
   - 对于不确定的信息，明确标注为"可能"或"疑似"

参考文档：
{context}

用户问题：
{query}

请严格按照以上规则回答：
"""
        
        # 创建 Prompt 模板
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "query"]
        )
        
        # 构建 QA 链
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.vectorstore.as_retriever(
                search_kwargs={"k": 3}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
    
    def ask(self, query: str):
        result = self.qa_chain.invoke({"query": query})
        return {
            "answer": result["result"],
            "sources": [doc.metadata.get("source", "") for doc in result["source_documents"]]
        }