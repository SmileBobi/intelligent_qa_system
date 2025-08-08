# vector_store.py
import os
from langchain_community.vectorstores import FAISS
from app.utils import rebuild_index


def load_vector_stores(embeddings, bidding_index_path, enterprise_index_path, bidding_json_path, enterprise_json_path):
    # 加载或重建索引
    for index_path, json_path in [(bidding_index_path, bidding_json_path),
                                  (enterprise_index_path, enterprise_json_path)]:
        try:
            FAISS.load_local(index_path, embeddings=embeddings, allow_dangerous_deserialization=True)
            print(f"{os.path.basename(index_path)} 索引加载成功，无需重建！")
        except Exception as e:
            print(f"{os.path.basename(index_path)} 索引加载失败: {e}，开始重建...")
            rebuild_index(json_path, index_path, embeddings)

    bidding_store = FAISS.load_local(bidding_index_path, embeddings, allow_dangerous_deserialization=True)
    enterprise_store = FAISS.load_local(enterprise_index_path, embeddings, allow_dangerous_deserialization=True)
    return bidding_store, enterprise_store
