import os
import sys

# 配置 Hugging Face 国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("=" * 50)
print("BGE-Reranker-Base 轻量级模型下载")
print("=" * 50)
print(f"使用镜像: {os.environ.get('HF_ENDPOINT', '默认')}")
print(f"Python版本: {sys.version}")
print("=" * 50)
print("模型信息:")
print("  名称: BAAI/bge-reranker-base")
print("  大小: 约500MB (比v2-m3小4.5倍)")
print("  适用: CPU环境，速度更快")
print("=" * 50)

try:
    from FlagEmbedding import FlagReranker
    
    print("\n开始下载/加载模型...")
    print("请耐心等待...")
    print("-" * 50)
    
    # 下载轻量级模型
    reranker = FlagReranker('BAAI/bge-reranker-base', use_fp16=True)
    
    print("-" * 50)
    print("✅ 模型下载/加载成功！")
    print("=" * 50)
    print("\n模型已缓存到本地，下次使用无需重新下载。")
    print("缓存位置: ~/.cache/flag_embedding/ 或当前目录下的 models--BAAI--bge-reranker-base/")
    
except Exception as e:
    print(f"\n❌ 下载失败: {e}")
    print("\n可能的解决方案:")
    print("1. 检查网络连接")
    print("2. 尝试更换镜像源 (修改 HF_ENDPOINT)")
    print("3. 手动从 https://huggingface.co/BAAI/bge-reranker-base 下载")
    print("4. 使用 git lfs 克隆: git lfs clone https://hf-mirror.com/BAAI/bge-reranker-base")
