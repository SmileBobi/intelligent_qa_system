# utils.py
import json
import os
from tqdm import tqdm
from langchain.schema import Document
from langchain_community.vectorstores import FAISS


def batch_list(data: list, batch_size: int):
    """将列表切分为指定大小的批次"""
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]


def rebuild_index(json_path, index_path, embeddings_model):
    """
    读取JSON文件，创建优化的文档内容，并构建FAISS索引
    """
    print(f"开始重建索引: {index_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)["data"]

    docs = []
    print(f"正在准备更适合嵌入的文档内容...")
    for item in tqdm(data, desc=f"正在处理 {os.path.basename(json_path)}"):
        content_str = ""
        if isinstance(item, dict):
            for key, value in item.items():
                if value is not None and value != '':
                    content_str += f"{key}: {value}\n"
        else:
            content_str = str(item)

        doc = Document(
            page_content=content_str.strip(),
            metadata={"source_data": json.dumps(item, ensure_ascii=False)}
        )
        docs.append(doc)

    texts = [doc.page_content for doc in docs]
    metadatas = [doc.metadata for doc in docs]
    batch_size = 64

    print(f"开始使用本地模型分批生成向量 (每批 {batch_size} 条)...")
    all_embeddings = []
    for batch_texts in tqdm(list(batch_list(texts, batch_size)), desc=f"正在嵌入 {os.path.basename(json_path)}"):
        batch_embeddings = embeddings_model.embed_documents(batch_texts)
        all_embeddings.extend(batch_embeddings)

    if not all_embeddings:
        raise ValueError("向量嵌入失败，未能生成任何向量。")

    text_embedding_pairs = list(zip(texts, all_embeddings))

    print("向量生成完毕，正在构建FAISS索引...")
    store = FAISS.from_embeddings(text_embedding_pairs, embeddings_model, metadatas=metadatas)
    store.save_local(index_path)
    print(f"索引 {index_path} 重建并保存成功！")
    return store
