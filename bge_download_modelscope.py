"""
使用ModelScope下载BGE-Reranker模型（国内更快）
"""
import os

# 安装modelscope: pip install modelscope
from modelscope import snapshot_download

print("=" * 50)
print("使用ModelScope下载BGE-Reranker模型")
print("=" * 50)

# 下载模型
model_dir = snapshot_download('BAAI/bge-reranker-v2-m3', cache_dir='./models')

print(f"模型下载完成，保存路径: {model_dir}")
print("=" * 50)

# 然后修改rerank.py使用本地模型路径
print("请修改 src/utils/rerank.py 中的模型路径为:")
print(f"reranker = FlagReranker('{model_dir}', use_fp16=True)")
