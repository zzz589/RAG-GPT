"""
Query Rewrite 模块

使用LLM根据对话历史重写用户查询，使模糊或不完整的问题变得更完整、更准确
"""
import requests
from typing import List, Tuple, Optional
from utils.load_config import LoadConfig

APPCFG = LoadConfig()

VOLCENGINE_API_URL = "https://ark.cn-beijing.volces.com/api/v3/responses"
VOLCENGINE_API_KEY = "5b256546-ce3f-4d5f-aa34-fc321bd03978"
VOLCENGINE_MODEL = "ep-20260303210926-224sq"
MAX_MESSAGE_LENGTH = 1000  # 最大message长度


def rewrite_query(message: str, chat_history, num_history: int = 3) -> str:
    """
    使用LLM根据对话历史重写用户查询

    参数:
        message: 用户当前的问题
        chat_history: 对话历史，可以是列表格式[[], []]或字符串格式"Chat history:\n [...]\n\n"
        num_history: 使用最近几轮对话历史，默认3轮

    返回:
        str: 重写后的查询，如果重写失败则返回原始查询
    """
    print(f"chat_history: {chat_history}")
    
    # 如果chat_history是字符串格式，需要解析出实际的对话历史
    if isinstance(chat_history, str):
        # 尝试从字符串中提取对话历史列表
        import re
        # 匹配类似 [['msg1', 'reply1'], ['msg2', 'reply2']] 的格式
        match = re.search(r'\[\[.*\]\]', chat_history, re.DOTALL)
        if match:
            try:
                import ast
                history_list = ast.literal_eval(match.group(0))
                print(f"Query Rewrite: 从字符串中解析出对话历史: {history_list}")
                chat_history = history_list
            except Exception as e:
                print(f"Query Rewrite: 解析字符串格式的对话历史失败: {e}")
                return message
        else:
            print(f"Query Rewrite: 字符串格式中未找到对话历史列表")
            return message
    
    if not chat_history:
        print(f"Query Rewrite: chat_history为空，使用原始问题进行检索")
        return message
    
    # 截断过长的message
    if len(message) > MAX_MESSAGE_LENGTH:
        message = message[:MAX_MESSAGE_LENGTH] + "..."
        print(f"警告：message过长，已截断到{MAX_MESSAGE_LENGTH}字符")
    
    # 提取指定数量的历史对话（包括问题和回答），添加序号
    chat_history_text = ""
    recent_history = chat_history[-num_history:]
    print(f"Query Rewrite: recent_history长度={len(recent_history)}, 内容={recent_history}")
    
    for i, msg in enumerate(recent_history, 1):
        print(f"Query Rewrite: 处理消息{i}, 类型={type(msg)}, 长度={len(msg) if hasattr(msg, '__len__') else 'N/A'}, 内容={msg}")
        
        # 支持列表和元组格式
        if isinstance(msg, (list, tuple)) and len(msg) >= 2:
            # 截断过长的历史消息
            user_msg = msg[0][:500] + "..." if len(msg[0]) > 500 else msg[0]
            bot_msg = msg[1][:500] + "..." if len(msg[1]) > 500 else msg[1]
            chat_history_text += f"回合 {i}\n用户: {user_msg}\n助手: {bot_msg}\n\n"
            print(f"Query Rewrite: 成功添加回合{i}")
        else:
            print(f"Query Rewrite: 跳过格式不正确的消息: type={type(msg)}, len={len(msg) if hasattr(msg, '__len__') else 'N/A'}")
    
    if not chat_history_text:
        print(f"Query Rewrite: chat_history_text为空，跳过重写")
        return message
    
    # 构建优化后的Query Rewrite prompt
    rewrite_prompt = f"""请根据以下对话历史，将用户的当前问题重写成**完整、可独立检索的问题**。

要求：
- 用词精确，去掉代词和上下文依赖
- 如果用户问题涉及多个概念或关系，尝试拆解或扩展查询，使每个概念都能被检索到
- 输出只是一行完整问题，不要添加解释、评论或多余标点

对话历史：
{chat_history_text}

用户当前问题：
{message}

请直接输出重写后的问题，不要有其他解释。"""

    print(f"\n========== Query Rewrite ==========")
    print(f"原始问题: {message}")
    print(f"对话历史: {chat_history_text[:200]}...")

    # 调用LLM进行Query Rewrite
    try:
        rewrite_headers = {
            "Authorization": f"Bearer {VOLCENGINE_API_KEY}",
            "Content-Type": "application/json"
        }

        rewrite_data = {
            "model": VOLCENGINE_MODEL,
            "stream": False,
            "input": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "你是一个查询重写助手，负责将用户的模糊或不完整的问题重写为更完整、更准确的问题，以便于文档检索。请直接输出重写后的问题，不要有其他解释。"
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": rewrite_prompt
                        }
                    ]
                }
            ]
        }

        rewrite_response = requests.post(VOLCENGINE_API_URL, headers=rewrite_headers, json=rewrite_data)
        rewrite_response.raise_for_status()
        rewrite_result = rewrite_response.json()

        # 提取重写后的查询
        if "output" in rewrite_result and len(rewrite_result["output"]) > 0:
            last_output = rewrite_result["output"][-1]
            if "content" in last_output and len(last_output["content"]) > 0:
                search_query = last_output["content"][0]["text"].strip()
            else:
                search_query = message
        else:
            search_query = message

        print(f"重写后的问题: {search_query}")
        print(f"========== Query Rewrite 结束 ==========\n")
        return search_query

    except Exception as e:
        print(f"Query Rewrite 失败，使用原始问题: {e}")
        return message
