import os
import sys

# 配置 Hugging Face 国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 可选：配置缓存目录（如果需要）
# os.environ['HF_HOME'] = 'D:/huggingface_cache'

# 可选：禁用SSL验证（如果遇到证书问题）
# os.environ['CURL_CA_BUNDLE'] = ''

print("=" * 50)
print("BGE-Reranker 模型下载")
print("=" * 50)
print(f"使用镜像: {os.environ.get('HF_ENDPOINT', '默认')}")
print(f"Python版本: {sys.version}")
print("=" * 50)

try:
    # 然后再加载 BGE-Reranker 模型
    from FlagEmbedding import FlagReranker
    
    print("开始下载/加载模型...")
    print("模型名称: BAAI/bge-reranker-v2-m3")
    print("模型大小: 约2.24GB")
    print("请耐心等待...")
    print("-" * 50)
    
    reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)
    
    print("-" * 50)
    print("✅ 模型下载/加载成功！")
    print("=" * 50)
    
except Exception as e:
    print(f"❌ 下载失败: {e}")
    print("\n可能的解决方案:")
    print("1. 检查网络连接")
    print("2. 尝试更换镜像源")
    print("3. 手动下载模型到本地")
    print("4. 使用较小的模型: BAAI/bge-reranker-base")
