from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
emb = model.encode("你好世界")
print(len(emb))