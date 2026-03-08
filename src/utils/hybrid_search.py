"""
轻量级Hybrid Search模块

结合向量检索和BM25关键词检索
适用于CPU环境的小型项目
"""
from typing import List, Tuple, Any
from rank_bm25 import BM25Okapi
import numpy as np


def hybrid_search(query: str, vector_results: List[Tuple[Any, float]], 
                  top_k: int = 20, alpha: float = 0.7, score_threshold: float = 0.3) -> List[Tuple[Any, float]]:
    """
    执行轻量级混合搜索
    
    参数:
        query: 查询字符串
        vector_results: 向量检索结果 [(doc, score), ...]
        top_k: 返回结果数量
        alpha: 融合权重，0=纯BM25, 1=纯向量, 0.7=70%向量+30%关键词
        score_threshold: 融合分数阈值，低于此值的文档将被过滤
    
    返回:
        混合排序后的结果 [(doc, score), ...]
    """
    if not vector_results:
        return []
    
    print(f"\n========== Hybrid Search ==========")
    print(f"原始文档数量: {len(vector_results)}")
    print(f"融合权重: 向量={alpha}, BM25={1-alpha}")
    
    # 1. 提取文档和向量分数
    docs = [doc for doc, score in vector_results]
    vector_scores = [score for doc, score in vector_results]
    
    # 2. 构建BM25索引（只针对向量检索的结果）
    tokenized_docs = []
    for doc in docs:
        if hasattr(doc, 'page_content'):
            text = doc.page_content
        else:
            text = str(doc)
        
        # 简单的分词：小写 + 按非字母数字分割
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        tokenized_docs.append(tokens)
    
    # 创建BM25索引
    bm25 = BM25Okapi(tokenized_docs)
    
    # 3. BM25检索
    import re
    query_tokens = re.findall(r'\b\w+\b', query.lower())
    bm25_scores = bm25.get_scores(query_tokens)
    
    # 4. 归一化分数
    # BM25分数归一化到 [0, 1]
    if max(bm25_scores) > 0:
        normalized_bm25 = bm25_scores / max(bm25_scores)
    else:
        normalized_bm25 = np.zeros(len(bm25_scores))
    
    # 向量分数归一化到 [0, 1]
    if max(vector_scores) > 0:
        normalized_vector = np.array(vector_scores) / max(vector_scores)
    else:
        normalized_vector = np.zeros(len(vector_scores))
    
    # 5. 融合分数（加权平均）
    hybrid_results = []
    for i, (doc, vector_score) in enumerate(vector_results):
        hybrid_score = alpha * normalized_vector[i] + (1 - alpha) * normalized_bm25[i]
        hybrid_results.append((doc, hybrid_score))
    
    # 6. 按分数降序排序
    hybrid_results.sort(key=lambda x: x[1], reverse=True)
    
    # 7. 过滤低于阈值的文档
    filtered_results = []
    for doc, score in hybrid_results:
        if score > score_threshold:
            filtered_results.append((doc, score))
    hybrid_results = filtered_results
    print(f"过滤后文档数量: {len(hybrid_results)}")
    
    # 8. 取前top_k个
    hybrid_results = hybrid_results[:top_k]
    
    print(f"Hybrid Search完成，返回 {len(hybrid_results)} 个文档")
    for i, (doc, score) in enumerate(hybrid_results[:5]):
        source = doc.metadata.get('file_name', doc.metadata.get('source', 'Unknown')) if hasattr(doc, 'metadata') else 'Unknown'
        print(f"  Rank {i+1}: score={score:.4f}, source={source}")
    print(f"========== Hybrid Search 结束 ==========\n")
    
    return hybrid_results
