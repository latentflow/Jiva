# ingest.py
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 支持的文件类型

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,      # 比 Unstructured 更稳定
    TextLoader,
    UnstructuredMarkdownLoader
)
from langchain_text_splitters import MarkdownHeaderTextSplitter
os.environ["ANONYMIZED_TELEMETRY"] = "false"

LOADER_MAPPING = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,  # 👈 改用这个
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
}

def load_document(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext in LOADER_MAPPING:
        print(f"📄 加载文档: {os.path.basename(file_path)} ({ext})")
        loader = LOADER_MAPPING[ext](file_path)
        documents = loader.load()
        
        print(f"   ✅ 成功加载 {len(documents)} 个文档对象")
        
        # 为所有文档添加或更新元数据
        for doc in documents:
            # 确保 source 元数据存在
            if "source" not in doc.metadata:
                doc.metadata["source"] = file_path
            # 添加文件类型元数据
            doc.metadata["file_type"] = ext
            # 添加文件名元数据
            doc.metadata["file_name"] = os.path.basename(file_path)
        
        print(f"   ✅ 已添加元数据: source, file_type, file_name")
        
        # 对 Markdown 文件进行特殊处理：按标题切分
        if ext == ".md":
            print(f"   📑 检测到 Markdown 文件，开始按标题切分")
            # 定义 Markdown 标题级别
            headers_to_split_on = [
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
            ]
            
            # 创建 Markdown 标题分块器
            markdown_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=headers_to_split_on,
                strip_headers=False  # 保留标题在内容中
            )
            
            # 按标题切分
            print(f"   🔍 正在分析 Markdown 标题结构...")
            md_header_splits = markdown_splitter.split_text(documents[0].page_content)
            
            print(f"   ✅ 按标题切分为 {len(md_header_splits)} 个块")
            
            # 对每个标题块再次进行递归分块（如果过长）
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )
            
            final_chunks = []
            for i, split in enumerate(md_header_splits):
                # 继承原始文档的元数据
                split.metadata.update(documents[0].metadata)
                
                # 检查块大小，如果过大则进一步分块
                if len(split.page_content) > 700:
                    print(f"   📏 块 {i+1} 过长 ({len(split.page_content)} 字符)，正在进一步分块...")
                    sub_chunks = text_splitter.split_documents([split])
                    print(f"      ✅ 已分为 {len(sub_chunks)} 个子块")
                    final_chunks.extend(sub_chunks)
                else:
                    final_chunks.append(split)
            
            print(f"   📊 Markdown 文件最终处理为 {len(final_chunks)} 个文本块")
            return final_chunks
        
        return documents
    raise ValueError(f"Unsupported file type: {ext}")

def ingest_documents(doc_dir: str = "./docs", persist_dir: str = "./chroma_db"):
    """将 docs 目录下的所有文档向量化并存入 Chroma"""
    print(f"🚀 开始文档处理流程")
    print(f"📁 文档目录: {doc_dir}")
    print(f"💾 向量存储目录: {persist_dir}")
    
    documents = []
    for file in os.listdir(doc_dir):
        file_path = os.path.join(doc_dir, file)
        if os.path.isfile(file_path):
            documents.extend(load_document(file_path))
    
    total_docs = len(documents)
    print(f"\n📋 文档加载完成，共 {total_docs} 个文档对象")
    
    # 对非 Markdown 文件（已加载但未分块的）进行分块
    final_documents = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    
    print("\n🔪 开始文本分块处理...")
    for i, doc in enumerate(documents):
        # 检查是否已经是分块后的文档（Markdown 已处理）
        if len(doc.page_content) > 700:
            # 对长文档进行分块，RecursiveCharacterTextSplitter 会自动保留元数据
            print(f"   📄 处理文档 {i+1}/{total_docs}: {doc.metadata.get('file_name', 'unknown')}")
            print(f"      📏 文档长度: {len(doc.page_content)} 字符")
            chunks = text_splitter.split_documents([doc])
            print(f"      ✅ 已分为 {len(chunks)} 个块")
            final_documents.extend(chunks)
        else:
            final_documents.append(doc)
    
    total_chunks = len(final_documents)
    print(f"\n✅ 文本分块完成，共生成 {total_chunks} 个文本块")
    
    # 嵌入模型（中文优化）
    print("\n🧠 初始化嵌入模型...")
    print(f"   🤖 模型: BAAI/bge-large-zh-v1.5")
    print(f"   💻 设备: CPU")
    
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-zh-v1.5",
        model_kwargs={"device": "cpu"}  # 显存不足可改 "cpu"
    )
    
    print("   ✅ 嵌入模型初始化完成")
    
    # 存入 Chroma
    print(f"\n📚 开始向量化和存储...")
    print(f"   📊 待处理文本块: {total_chunks}")
    print(f"   💾 存储目录: {persist_dir}")
    
    vectorstore = Chroma.from_documents(
        documents=final_documents,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    
    vectorstore.persist()
    print(f"   ✅ 向量化和存储完成")
    print(f"\n🎉 处理完成！")
    print(f"📊 统计信息:")
    print(f"   - 原始文档数: {total_docs}")
    print(f"   - 生成文本块数: {total_chunks}")
    print(f"   - 存储位置: {persist_dir}")
    print(f"\n💡 提示: 现在可以通过 Web API 或 Gradio 界面查询文档内容了！")

if __name__ == "__main__":
    # 确保 docs 目录存在
    os.makedirs("./docs", exist_ok=True)
    print("请将 PDF/Word/MD 文件放入 ./docs 目录，然后按回车继续...")
    input()
    ingest_documents()