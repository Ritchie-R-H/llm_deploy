# api/ingest_li.py
import os
from pathlib import Path
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding

def main():
    base = Path(__file__).parent
    data_dir = base / "knowledge"
    storage_dir = base / "li_storage"

    if not data_dir.exists():
        raise FileNotFoundError(f"知识库目录不存在：{data_dir}")

    print(f"[Ingest] 读取文档目录: {data_dir}")
    docs = SimpleDirectoryReader(str(data_dir)).load_data()
    if not docs:
        raise RuntimeError("知识库为空，请至少放入一个文件。")

    # 分块策略
    Settings.text_splitter = SentenceSplitter(chunk_size=800, chunk_overlap=150)

    # ✅ 使用 OpenAI Embedding 模型
    #    你需要设置 OPENAI_API_KEY 环境变量
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    print(f"[Ingest] 文档数: {len(docs)}，开始构建索引…")
    index = VectorStoreIndex.from_documents(docs)

    storage_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(storage_dir))
    print(f"[Ingest] ✅ 索引已保存到: {storage_dir.resolve()}")

if __name__ == "__main__":
    main()
