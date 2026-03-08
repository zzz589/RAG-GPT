"""
工具函数

提供各种工具函数，如令牌计数等
"""
import tiktoken  # 分词器


def count_num_tokens(text: str, model: str) -> int:
    """
    计算文本中的令牌数量

    参数:
        text (str): 要计算令牌的文本
        model (str): 使用的模型名称

    返回:
        int: 文本中的令牌数量
    """
    try:
        # 尝试使用模型对应的分词器
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # 如果模型不被支持，使用默认分词器
        print(f"模型 {model} 不支持自动映射分词器，使用默认分词器 cl100k_base")
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))
