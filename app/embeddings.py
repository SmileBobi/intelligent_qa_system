# 嵌入模型管理
import torch
from langchain_community.embeddings import HuggingFaceBgeEmbeddings


def load_embeddings():
    print("正在初始化本地嵌入模型 BAAI/bge-base-zh-v1.5...")
    print("（首次运行会下载模型文件，大小约400-500MB，请耐心等待...）")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"检测到嵌入模型将使用的设备: {device}")

    # embeddings = HuggingFaceBgeEmbeddings(
    #     model_name="BAAI/bge-base-zh-v1.5",
    #     model_kwargs={"device": device},
    #     encode_kwargs={"normalize_embeddings": True}
    # )

    embeddings = HuggingFaceBgeEmbeddings(
        model_name="E:\\ai\\models\\bge-base-zh-v1.5",
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("本地嵌入模型加载成功！")
    return embeddings
