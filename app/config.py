# 配置参数
import os

# 配置信息
# API_KEY = "sk-aa9ac612575f4cffb71e8e2e537a4e50"  # 替换为你的API密钥
# API_BASE = "https://api.deepseek.com/v1/models"  # DeepSeek API地址 需要充钱才能用
# MODEL_NAME = "deepseek-chat"  # 使用的模型名称

# API_KEY = "sk-8c99bbe5be3344a888ddd08d14cc8d65"  # ！！！请替换为您的真实有效密钥！！！
# API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1/models"  # 阿里云 API地址 有免费额度
# MODEL_NAME = "qwen-max"
# MODEL_NAME = "qwen-plus"
# MODEL_NAME = "qwen-turbo"

API_KEY = "sk-8ltHAaRsRD2SMFURe6tsy1lcBySE2BGr67Qg3Ucl7QpiCM9J"  # 替换为你的API密钥
API_BASE = "https://api.fe8.cn/v1"  # DevAGI API地址 需要充钱才能用
MODEL_NAME = "gpt-3.5-turbo"  # 使用的模型名称

# 路径配置
BIDDING_INDEX_PATH = "../data/bidding_index"
ENTERPRISE_INDEX_PATH = "../data/enterprise_data"
BIDDING_JSON_PATH = "../data/bidding_index.json"
ENTERPRISE_JSON_PATH = "../data/enterprise_data.json"

# 其他配置
TEMPERATURE = 0.1
HF_ENDPOINT = "https://hf-mirror.com"
os.environ["HF_ENDPOINT"] = HF_ENDPOINT