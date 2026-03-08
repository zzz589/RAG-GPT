"""
文档摘要生成

使用 OpenAI 模型生成 PDF 文档的摘要
"""
from langchain.document_loaders import PyPDFLoader, PyMuPDFLoader  # PDF 文档加载器
from utils.utilities import count_num_tokens  # 令牌计数
import requests  # HTTP 请求
import os  # 操作系统功能


class Summarizer:
    """
    文档摘要生成类

    使用火山引擎模型生成 PDF 文档的摘要

    方法:
        summarize_the_pdf:
            生成 PDF 文档的摘要

        get_llm_response:
            获取模型的响应
    """

    @staticmethod
    def summarize_the_pdf(
        file_dir: str,
        max_final_token: int,
        token_threshold: int,
        gpt_model: str,
        temperature: float,
        summarizer_llm_system_role: str,
        final_summarizer_llm_system_role: str,
        character_overlap: int
    ):
        """
        生成 PDF 文档的摘要

        参数:
            file_dir (str): PDF 文件路径
            max_final_token (int): 最终摘要的最大令牌数
            token_threshold (int): 令牌计数减少的阈值
            gpt_model (str): 模型名称
            temperature (float): 温度参数
            summarizer_llm_system_role (str): 摘要器的系统角色
            final_summarizer_llm_system_role (str): 最终摘要器的系统角色
            character_overlap (int): 页面间的字符重叠

        返回:
            str: 最终的摘要内容
        """
        # 调试信息
        print(f"文件路径: {file_dir}")
        print(f"文件是否存在: {os.path.exists(file_dir)}")
        if os.path.exists(file_dir):
            print(f"文件大小: {os.path.getsize(file_dir)} 字节")
            print(f"文件权限: {oct(os.stat(file_dir).st_mode)[-3:]}")
        
        # 加载 PDF 文档
        docs = []
        try:
            print("开始使用 PyMuPDFLoader 加载文档...")
            docs = PyMuPDFLoader(file_dir).load()
            print(f"PyMuPDFLoader 加载成功，文档长度: {len(docs)}")
        except Exception as e:
            print(f"PyMuPDFLoader 加载失败: {e}")
            try:
                print("尝试使用 PyPDFLoader 加载文档...")
                docs = PyPDFLoader(file_dir).load()
                print(f"PyPDFLoader 加载成功，文档长度: {len(docs)}")
            except Exception as e2:
                print(f"PyPDFLoader 加载失败: {e2}")
                return f"加载文档失败: {str(e2)}"

        # 计算每个页面的最大摘要令牌数
        if not docs:
            return "文档为空，无法生成摘要"
            
        max_summarizer_output_token = int(
            max_final_token/len(docs)) - token_threshold
        full_summary = ""
        counter = 1
        print("正在生成摘要...")

        # 如果文档有多个页面
        if len(docs) > 1:
            for i in range(len(docs)):
                # 处理页面内容，添加前后页面的重叠部分
                if i == 0:  # 第一页
                    prompt = docs[i].page_content + \
                        docs[i+1].page_content[:character_overlap]
                # 中间页面
                elif i < len(docs)-1:
                    prompt = docs[i-1].page_content[-character_overlap:] + \
                        docs[i].page_content + \
                        docs[i+1].page_content[:character_overlap]
                else:  # 最后一页
                    prompt = docs[i-1].page_content[-character_overlap:] + \
                        docs[i].page_content

                # 格式化系统角色
                summarizer_llm_system_role = summarizer_llm_system_role.format(
                    max_summarizer_output_token)

                # 获取模型响应
                full_summary += Summarizer.get_llm_response(
                    gpt_model,
                    temperature,
                    summarizer_llm_system_role,
                    prompt=prompt
                )
        else:  # 如果文档只有一页
            if docs:
                full_summary = docs[0].page_content
                print(f"有1页，正在生成摘要...")
                print(f"页面内容长度: {len(full_summary)} 字符")
            else:
                return "文档为空，无法生成摘要"

        print(f"Page {counter} was summarized. ", end="")
        counter += 1
        print("\nFull summary token length:", count_num_tokens(
            full_summary, model=gpt_model))

        # 生成最终摘要
        final_summary = Summarizer.get_llm_response(
            gpt_model,
            temperature,
            final_summarizer_llm_system_role,
            prompt=full_summary
        )
        return final_summary

    @staticmethod
    def get_llm_response(gpt_model: str, temperature: float, llm_system_role: str, prompt: str):
        """
        获取模型的响应

        参数:
            gpt_model (str): 模型名称
            temperature (float): 温度参数
            llm_system_role (str): 系统角色
            prompt (str): 输入提示

        返回:
            str: 模型的响应内容
        """
        # 火山引擎 API 配置
        VOLCENGINE_API_URL = "https://ark.cn-beijing.volces.com/api/v3/responses"
        VOLCENGINE_API_KEY = os.getenv("OPENAI_API_KEY")  # 从环境变量获取 API key

        # 构建请求头
        headers = {
            "Authorization": f"Bearer {VOLCENGINE_API_KEY}",
            "Content-Type": "application/json"
        }

        # 构建请求数据
        data = {
            "model": gpt_model,
            "stream": False,  # 非流式响应
            "input": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": llm_system_role
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt
                        }
                    ]
                }
            ]
        }

        try:
            # 发送请求
            response = requests.post(VOLCENGINE_API_URL, headers=headers, json=data)
            response.raise_for_status()
            result = response.json()

            # 提取响应内容
            if "output" in result and len(result["output"]) > 0:
                last_output = result["output"][-1]
                if "content" in last_output and len(last_output["content"]) > 0:
                    return last_output["content"][0]["text"]
                else:
                    return "无法获取响应内容"
            else:
                return "无法获取响应内容"
        except requests.exceptions.RequestException as e:
            print(f"API 调用错误: {e}")
            return f"API 调用失败: {str(e)}"
