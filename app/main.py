import os
import shutil
import time
from config import API_KEY, API_BASE, MODEL_NAME, BIDDING_INDEX_PATH, ENTERPRISE_INDEX_PATH, BIDDING_JSON_PATH, ENTERPRISE_JSON_PATH, TEMPERATURE
from embeddings import load_embeddings
from vector_store import load_vector_stores
from qa_system import create_qa_system, IntelligentQASystem

def main():
    print("\n" + "=" * 80)
    print("🚨 欢迎使用智能招投标采购问答系统")
    print("🚨 重要提示：首次运行或更换数据/模型后，请务必删除旧的FAISS索引目录！")
    print("=" * 80 + "\n")

    # 自动删除旧索引（建议首次运行时取消注释）
    # for path_to_remove in [BIDDING_INDEX_PATH, ENTERPRISE_INDEX_PATH]:
    #      if os.path.exists(path_to_remove):
    #          shutil.rmtree(path_to_remove)
    #          print(f"已自动删除旧索引目录: {path_to_remove}")

    print(f"使用LLM: {MODEL_NAME}")
    print(f"使用本地嵌入模型: BAAI/bge-base-zh-v1.5\n")

    try:
        # 加载嵌入模型
        embeddings = load_embeddings()
        # 加载向量存储
        bidding_store, enterprise_store = load_vector_stores(
            embeddings,
            BIDDING_INDEX_PATH,
            ENTERPRISE_INDEX_PATH,
            BIDDING_JSON_PATH,
            ENTERPRISE_JSON_PATH
        )
        # 创建问答系统
        qa_system = create_qa_system(
            bidding_store,
            enterprise_store,
            api_base=API_BASE,
            api_key=API_KEY,
            model_name=MODEL_NAME,
            temperature=TEMPERATURE
        )
        print("\n" + "=" * 80)
        print("✅ 系统初始化成功！已进入连续问答模式。")
        print("=" * 80 + "\n")

        # 循环提问
        while True:
            user_question = input("请输入您的问题 (输入 '退出' 或 'exit' 来结束): \n> ")
            if user_question.lower() in ["退出", "exit"]:
                print("\n感谢使用，再见！")
                break

            if not user_question.strip():
                print("\n[系统提示] 您输入的问题为空，请重新输入。")
                continue

            print("\n[AI助手] 正在思考中，请稍候...")
            start_time = time.time()
            answer = qa_system.query(user_question)
            end_time = time.time()

            print(f"\n[AI助手]:\n{answer}")
            print(f"\n(本次回答耗时: {end_time - start_time:.2f} 秒)")
            print("\n" + "-" * 80 + "\n")

    except Exception as e:
        print(f"\n[致命错误] 系统初始化或运行过程中发生错误: {e}")
        print("程序已终止。请检查配置、网络或依赖项。")

if __name__ == "__main__":
    main()