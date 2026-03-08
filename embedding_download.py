import os
# 配置 Hugging Face 国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("=" * 50)
print("BGE 嵌入模型下载")
print("=" * 50)
print(f"使用镜像: {os.environ.get('HF_ENDPOINT', '默认')}")
print("模型名称: BAAI/bge-small-zh-v1.5")
print("模型大小: 约300MB")
print("请耐心等待...")
print("-" * 50)

try:
    from sentence_transformers import SentenceTransformer
    # 下载并保存模型
    model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
    # 保存到本地
    model.save('./models--BAAI--bge-small-zh-v1.5')
    print("-" * 50)
    print("✅ 模型下载/保存成功！")
    print(f"模型保存路径: ./models--BAAI--bge-small-zh-v1.5")
    print("=" * 50)
except Exception as e:
    print(f"❌ 下载失败: {e}")