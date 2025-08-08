import streamlit as st
from app.qa_system import create_qa_system
import time
from app.config import (
    API_KEY,
    API_BASE,
    MODEL_NAME
)
from app.embeddings import load_embeddings
from app.vector_store import load_vector_stores

# 初始化问答系统
@st.cache_resource
def init_qa():
    embeddings = load_embeddings()
    bidding_store, enterprise_store = load_vector_stores(
        embeddings,
        './data/bidding_index',
        './data/enterprise_data',
        './data/bidding_index.json',
        './data/enterprise_data.json'
    )
    qa_system = create_qa_system(
        bidding_store,
        enterprise_store,
        api_base=API_BASE,
        api_key=API_KEY,
        model_name=MODEL_NAME,
        temperature=0.1,
        isEnablePrompt=True
    )
    return qa_system

qa = init_qa()

# 初始化页面
st.set_page_config(page_title="招投标智能问答系统", layout="wide")
st.title("📄 招投标智能问答系统")

st.markdown("""
本系统可基于招标公告与企业资料，为用户提供智能问答服务。

🧠 支持多文档检索 + GPT 回答 + 多轮对话。
""")

# 初始化 session_state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 用户输入
question = st.chat_input("请输入您的问题...")

# 展示历史对话
for role, content in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(content)

# 如果有新问题输入
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("🤖 正在生成答案..."):
            # 构造历史上下文
            chat_context = st.session_state.chat_history[-6:]  # 最多取最近6轮，避免超长
            history_text = "\n".join(
                [f"{role}: {content}" for role, content in chat_context]
            )
            full_prompt = history_text + f"\nuser: {question}"

            start = time.time()
            answer = qa.query(full_prompt)
            elapsed = time.time() - start

            st.success(answer)
            st.caption(f"⏱️ 回答耗时：{elapsed:.2f} 秒")

    # 更新历史
    st.session_state.chat_history.append(("user", question))
    st.session_state.chat_history.append(("assistant", answer))

# 重置按钮
if st.button("🧹 清空对话"):
    st.session_state.chat_history = []
