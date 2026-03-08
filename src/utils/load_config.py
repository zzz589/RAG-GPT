
"""
配置加载和管理

加载应用配置，设置 OpenAI API 凭证，
管理目录结构，初始化必要的目录
"""
import openai
import os
from dotenv import load_dotenv  # 加载环境变量
import yaml  # YAML 配置文件处理
from langchain.embeddings import SentenceTransformerEmbeddings
# 🧠 NOTE:上述import出现环境兼容问题
# pip install huggingface_hub==0.23.0
# pip install transformers==4.41.2
# pip install sentence-transformers==2.7.0
from pyprojroot import here  # 项目根目录
import shutil  # 目录操作
# 🧠 NOTE:嵌入模型和对话模型
# 嵌入模型：BAAI/bge-small-zh-v1.5，用于将文本转换为向量表示
# 对话模型：deepseek-v3.2-251201
# rerank模型：BAAI/bge-reranker-v2-m3

# 尝试加载 api.env 文件
env_path = here("api.env")
if os.path.exists(env_path):
    load_dotenv(env_path)
else:
    load_dotenv()


class LoadConfig:
    """
    配置加载和管理类

    从 'app_config.yml' 文件加载各种配置设置，包括：
    - 语言模型 (LLM) 配置
    - 检索配置
    - 摘要器配置
    - 内存配置
    
    同时设置 OpenAI API 凭证，并执行目录相关操作
    """

    def __init__(self) -> None:
        """
        初始化配置加载器
        
        加载配置文件，初始化各种配置参数，
        加载 OpenAI 凭证，创建和清理必要的目录
        """
        # 加载 YAML 配置文件，指定 UTF-8 编码
        with open(here("configs/app_config.yml"), encoding='utf-8') as cfg:
            app_config = yaml.load(cfg, Loader=yaml.FullLoader)

        # 语言模型配置
        self.llm_engine = app_config["llm_config"]["engine"]  # 语言模型引擎
        self.llm_system_role = app_config["llm_config"]["llm_system_role"]  # 系统角色提示
        self.persist_directory = str(here(
            app_config["directories"]["persist_directory"]))  # 预处理文档的向量数据库目录
        self.custom_persist_directory = str(here(
            app_config["directories"]["custom_persist_directory"]))  # 上传文档的向量数据库目录
        model_path = str(here('models--BAAI--bge-small-zh-v1.5'))
        if os.path.exists(model_path):
            print(f"使用本地嵌入模型: {model_path}")
            self.embedding_model = SentenceTransformerEmbeddings(model_name=model_path)
        else:
            print("使用HuggingFace在线模型: BAAI/bge-small-zh-v1.5")
            self.embedding_model = SentenceTransformerEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

        # 检索配置
        self.data_directory = app_config["directories"]["data_directory"]  # 数据目录
        self.data_directory_2 = app_config["directories"]["data_directory_2"]  # 数据目录2
        self.k = app_config["retrieval_config"]["k"]  # 检索结果数量
        self.embedding_model_engine = app_config["embedding_model_config"]["engine"]  # 嵌入模型引擎
        self.chunk_size = app_config["splitter_config"]["chunk_size"]  # 文档分块大小
        self.chunk_overlap = app_config["splitter_config"]["chunk_overlap"]  # 分块重叠大小

        # 摘要器配置
        self.max_final_token = app_config["summarizer_config"]["max_final_token"]  # 最终摘要最大 token 数
        self.token_threshold = app_config["summarizer_config"]["token_threshold"]  # token 阈值
        self.summarizer_llm_system_role = app_config["summarizer_config"]["summarizer_llm_system_role"]  # 摘要器系统角色
        self.character_overlap = app_config["summarizer_config"]["character_overlap"]  # 页面间字符重叠
        self.final_summarizer_llm_system_role = app_config[
            "summarizer_config"]["final_summarizer_llm_system_role"]  # 最终摘要器系统角色
        self.temperature = app_config["llm_config"]["temperature"]  # 语言模型温度参数

        # Rerank配置（从配置文件读取）
        self.rerank_config = app_config["retrieval_config"]["rerank"]
        print(f"Rerank配置: {self.rerank_config}")

        # 内存配置
        self.number_of_q_a_pairs = app_config["memory"]["number_of_q_a_pairs"]  # 记忆的 Q&A 对数

        # 加载 OpenAI 凭证
        self.load_openai_cfg()

        # 创建和清理目录
        self.create_directory(self.persist_directory)  # 创建预处理文档的向量数据库目录
        self.remove_directory(self.custom_persist_directory)  # 清理上传文档的向量数据库（确保每次上传都是新的）

    def load_openai_cfg(self):
        """
        加载 OpenAI 配置设置

        设置 OpenAI API 配置，包括：
        - API 类型
        - 基础 URL
        - API 版本
        - API 密钥
        
        这些配置从环境变量中读取
        """
        openai.api_type = os.getenv("OPENAI_API_TYPE")
        openai.api_base = os.getenv("OPENAI_API_BASE")
        print(f"openai.api_base: {openai.api_base}")
        openai.api_version = os.getenv("OPENAI_API_VERSION")
        openai.api_key = os.getenv("OPENAI_API_KEY")

    def create_directory(self, directory_path: str):
        """
        创建目录（如果不存在）

        参数:
            directory_path (str): 要创建的目录路径
        """
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)

    def remove_directory(self, directory_path: str):
        """
        删除指定目录

        参数:
            directory_path (str): 要删除的目录路径

        异常:
            OSError: 如果删除过程中发生错误

        返回:
            None
        """
        if os.path.exists(directory_path):
            try:
                shutil.rmtree(directory_path)
                print(f"The directory '{directory_path}' has been successfully removed.")
            except OSError as e:
                print(f"Error: {e}")
        # 目录不存在时静默返回（预期行为）
