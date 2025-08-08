# qa_system.py
import requests
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate


class IntelligentQASystem:
    def __init__(self, bidding_store, enterprise_store, llm, prompt):
        self.bidding_retriever = bidding_store.as_retriever(search_kwargs={"k": 5})
        self.enterprise_retriever = enterprise_store.as_retriever(search_kwargs={"k": 5})
        self.llm = llm
        self.prompt = prompt

    def query(self, question, isEnablePrompt=True):
        """
        执行一次完整的问答流程
        """
        try:
            # 使用 .invoke() 替代已弃用的 .get_relevant_documents()
            bidding_docs = self.bidding_retriever.invoke(question)
            enterprise_docs = self.enterprise_retriever.invoke(question)

            if isEnablePrompt:
                context_bidding = "\n\n".join([doc.page_content for doc in bidding_docs])
                context_enterprise = "\n\n".join([doc.page_content for doc in enterprise_docs])

                inputs = {
                    "context_bidding": context_bidding,
                    "context_enterprise": context_enterprise,
                    "question": question
                }
                chain = self.prompt | self.llm
                response = chain.invoke(inputs)
            else:
                context = "\n".join([doc.page_content for doc in bidding_docs + enterprise_docs])
                full_prompt = f"{context}\n\n问题：{question}\n回答："
                response = self.llm.invoke(full_prompt)
            return response.content
        except Exception as e:
            return f"查询失败: {str(e)}. 请检查嵌入模型或API连接。"


def create_qa_system(bidding_store, enterprise_store, api_base=None, api_key=None, model_name="gpt-3.5-turbo",
                     temperature=0.1, isEnablePrompt=False):
    # 检查API连接
    def check_api_health(base_url, key):
        print("正在检查LLM API连接...")
        try:
            headers = {"Authorization": f"Bearer {key}"}
            response = requests.get(f"{base_url}/models", headers=headers, timeout=10)
            if response.status_code != 200:
                raise ValueError(f"API状态码: {response.status_code} - {response.text}")
            print("LLM API连接成功！")
        except Exception as e:
            raise ConnectionError(f"LLM API连接失败: {str(e)}. 请检查API_BASE、API_KEY和网络。")

    if api_base and api_base != 'https://api.fe8.cn/v1':
        check_api_health(api_base, api_key)

    if api_base == 'https://api.fe8.cn/v1':
        # DevAGI的连接方式
        from dotenv import load_dotenv, find_dotenv

        _ = load_dotenv(find_dotenv())
        llm = ChatOpenAI(model=model_name)

    else:
        # key，url的连接方式
        llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_base=api_base,
            openai_api_key=api_key
        )

    # 开启 prompt
    if isEnablePrompt:
        print("已启用prompt！")
        prompt_template = """你是一个专业的招投标采购AI助手。请根据下面提供的“检索到的招标文档”和“检索到的企业文档”中的信息，来全面、准确地回答用户的问题。
    
                        请遵循以下规则：
                        1.  答案必须完全基于提供的上下文信息，禁止编造或使用外部知识。
                        2.  如果提供的信息足以回答问题，请清晰、有条理地组织答案。
                        3.  如果提供的信息不包含与问题相关的任何内容，请明确回答：“根据现有资料，无法回答该问题。”
                        4.  在回答时，不要提及“根据检索到的信息”或“根据上下文”等词语，直接给出答案。
                        
                        ---
                        [检索到的招标文档]
                        {context_bidding}
                        ---
                        [检索到的企业文档]
                        {context_enterprise}
                        ---
                        
                        [用户问题]
                        {question}
                        
                        [你的回答]
                        """
        PROMPT = PromptTemplate(template=prompt_template,
                                input_variables=["context_bidding", "context_enterprise", "question"])
    else:
        print("未启用prompt！")
        PROMPT = None

    return IntelligentQASystem(bidding_store, enterprise_store, llm, PROMPT)
