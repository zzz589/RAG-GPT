"""
Rerank 模块

使用重排序模型对向量检索结果进行精细化排序
"""
from typing import List, Tuple, Any
import requests

# 全局变量，用于缓存BGE模型
_bge_reranker = None


def rerank_documents(query: str, documents: List[Any], top_n: int = 5, 
                            rerank_model: str = "cohere", api_key: str = None, 
                            score_threshold: float = -12.0) -> List[Tuple[Any, float]]:
    """
    对检索到的文档进行重排序

    参数:
        query: 用户查询
        documents: 检索到的文档列表（每个文档需要有page_content属性）
        top_n: 返回前N个最相关的文档
        rerank_model: 重排序模型，可选 "cohere" 或 "bge"
        api_key: API密钥（用于cohere）
        score_threshold: BGE分数阈值，低于此值的文档将被过滤（BGE分数是负数）

    返回:
        List[Tuple[Any, float]]: 重排序后的文档及其分数列表
    """
    if not documents:
        return []
    
    print(f"\n========== Rerank ==========")
    print(f"原始文档数量: {len(documents)}")
    print(f"重排序模型: {rerank_model}")
    print(f"返回Top-{top_n}")
    
    try:
        if rerank_model == "cohere":
            return _rerank_with_cohere(query, documents, top_n, api_key)
        elif rerank_model == "bge":
                    return _rerank_with_bge(query, documents, top_n, score_threshold)
        else:
            print(f"不支持的rerank模型: {rerank_model}")
            # 如果模型不支持，返回原始文档（分数设为0）
            return [(doc, 0.0) for doc in documents[:top_n]]
    except Exception as e:
        print(f"Rerank失败: {e}")
        # 失败时返回原始文档
        return [(doc, 0.0) for doc in documents[:top_n]]


def _rerank_with_cohere(query: str, documents: List[Any], top_n: int, api_key: str) -> List[Tuple[Any, float]]:
    """使用Cohere Rerank API进行重排序"""
    if not api_key:
        print("警告: 未提供Cohere API密钥，跳过rerank")
        return [(doc, 0.0) for doc in documents[:top_n]]
    
    # 提取文档内容
    doc_texts = []
    for doc in documents:
        if hasattr(doc, 'page_content'):
            doc_texts.append(doc.page_content)
        elif isinstance(doc, str):
            doc_texts.append(doc)
        else:
            doc_texts.append(str(doc))
    
    # 调用Cohere Rerank API
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "rerank-multilingual-v3.0",
        "query": query,
        "documents": doc_texts,
        "top_n": top_n
    }
    
    response = requests.post(
        "https://api.cohere.com/v1/rerank",
        headers=headers,
        json=data
    )
    response.raise_for_status()
    result = response.json()
    
    # 根据rerank结果重新排序文档
    reranked_docs = []
    for item in result.get("results", []):
        index = item["index"]
        score = item["relevance_score"]
        reranked_docs.append((documents[index], score))
    
    print(f"Rerank完成，返回 {len(reranked_docs)} 个文档")
    for i, (doc, score) in enumerate(reranked_docs):
        source = doc.metadata.get('file_name', doc.metadata.get('source', 'Unknown')) if hasattr(doc, 'metadata') else 'Unknown'
        print(f"  Rank {i+1}: score={score:.4f}, source={source}")
    
    print(f"========== Rerank 结束 ==========\n")
    return reranked_docs


def _rerank_with_bge(query: str, documents: List[Any], top_n: int = 5, score_threshold: float = -12.0) -> List[Tuple[Any, float]]:
    """使用BGE-Reranker进行重排序（需要本地模型）"""
    global _bge_reranker
    try:
        # 尝试导入FlagEmbedding
        from FlagEmbedding import FlagReranker
        
        # 初始化reranker（模型会在第一次使用时下载）
        # 可选模型：
        # - BAAI/bge-reranker-v2-m3 (推荐，2.24GB，效果最好)
        # - BAAI/bge-reranker-large (1.2GB，效果较好)
        # - BAAI/bge-reranker-base (500MB，效果一般，下载快)
        if _bge_reranker is None:
            # 加载本地模型
            import os
            # 本地模型路径（包含snapshots子目录）
            # 优先使用较小的模型以提高CPU上的速度
            model_paths = [
                'models--BAAI--bge-reranker-base/snapshots/2cfc18c9415c912f9d8155881c133215df768a70',  # 500MB，CPU友好
                # 'models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e',  # 2.24GB
            ]
            model_path = None
            for mp in model_paths:
                if os.path.exists(mp):
                    model_path = mp
                    break
            
            if model_path is None:
                print("警告: 本地模型路径不存在，将尝试从HuggingFace下载轻量级模型...")
                model_path = 'BAAI/bge-reranker-base'  # 使用轻量级模型
            
            print(f"加载BGE轻量级模型 (500MB，CPU优化): {model_path}")
            _bge_reranker = FlagReranker(model_path, use_fp16=True)
            print("✓ BGE轻量级模型加载完成 (500MB，适合CPU运行)")
        else:
            print("使用缓存的BGE模型")
        
        reranker = _bge_reranker
        # 准备输入数据
        pairs = []
        for doc in documents:
            if hasattr(doc, 'page_content'):
                pairs.append([query, doc.page_content])
            elif isinstance(doc, str):
                pairs.append([query, doc])
            else:
                pairs.append([query, str(doc)])
        
        # 计算分数
        scores = reranker.compute_score(pairs)
        
        # 将文档和分数配对
        doc_scores = list(zip(documents, scores))
        
        # 按分数降序排序（分数越高越相关）
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 过滤低于阈值的文档（BGE分数是负数，越大越相关）
        filtered_results = []
        for doc, score in doc_scores:
            if score > score_threshold:
                filtered_results.append((doc, score))
        doc_scores = filtered_results
        print(f"Rerank过滤后文档数量: {len(doc_scores)}")
        
        # 取前top_n个
        reranked_docs = doc_scores[:top_n]
        
        print(f"Rerank完成，返回 {len(reranked_docs)} 个文档")
        for i, (doc, score) in enumerate(reranked_docs):
            source = doc.metadata.get('file_name', doc.metadata.get('source', 'Unknown')) if hasattr(doc, 'metadata') else 'Unknown'
            print(f"  Rank {i+1}: score={score:.4f}, source={source}")
        
        print(f"========== Rerank 结束 ==========\n")
        return reranked_docs
        
    except ImportError:
        print("警告: 未安装FlagEmbedding，跳过BGE rerank")
        print("请安装: pip install FlagEmbedding")
        return [(doc, 0.0) for doc in documents[:top_n]]
    except Exception as e:
        print(f"BGE Rerank失败: {e}")
        return [(doc, 0.0) for doc in documents[:top_n]]
