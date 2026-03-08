"""
手动上传数据脚本

将 data/docs 目录中的 PDF 文档处理成向量数据库
"""
import os
from utils.prepare_vectordb import PrepareVectorDB  # 向量数据库准备
from utils.load_config import LoadConfig  # 加载配置

# 加载配置
CONFIG = LoadConfig()


def upload_data_manually() -> None:
    """
    手动上传数据到向量数据库

    为 data/docs 目录中的每个 PDF 文件创建单独的向量数据库
    保存在 data/vectordb/processed/chroma/ 目录下，以文件名命名

    返回:
        None
    """
    # 使用 data/docs 目录
    data_directory = CONFIG.data_directory
    
    # 检查数据目录是否存在
    if not os.path.exists(data_directory):
        print(f"Error: Data directory {data_directory} does not exist.")
        return None

    # 检查目录中是否有 PDF 文件
    data_files = [f for f in os.listdir(data_directory) if f.lower().endswith('.pdf')]
    if not data_files:
        print(f"Error: No PDF files found in {data_directory}")
        return None

    print(f"Found {len(data_files)} PDF files in {data_directory}:")
    for file in data_files:
        print(f"- {file}")

    # 为每个 PDF 文件创建单独的向量数据库
    for pdf_file in data_files:
        # 获取文件名（不含扩展名）
        file_name = os.path.splitext(pdf_file)[0]
        # 完整的文件路径
        file_path = os.path.join(data_directory, pdf_file)
        # 向量数据库保存目录
        persist_dir = os.path.join(CONFIG.persist_directory, file_name)

        print(f"\nProcessing {pdf_file}...")
        print(f"Target vector database directory: {persist_dir}")

        # 创建向量数据库准备实例
        prepare_vectordb_instance = PrepareVectorDB(
            data_directory=[file_path],  # 当前文件
            persist_directory=persist_dir,  # 以文件名为目录
            embedding_model_engine=CONFIG.embedding_model_engine,  # 嵌入模型引擎
            chunk_size=CONFIG.chunk_size,  # 文档分块大小
            chunk_overlap=CONFIG.chunk_overlap  # 分块重叠大小
        )

        # 检查向量数据库是否已存在（检查与文件名同名的目录）
        vectordb_exists = os.path.exists(persist_dir) and len(os.listdir(persist_dir)) > 0

        if not vectordb_exists:
            # 创建并保存向量数据库
            print(f"Creating vector database for {pdf_file}...")
            prepare_vectordb_instance.prepare_and_save_vectordb()
            print(f"Vector database created successfully for {pdf_file}")
        else:
            print(f"VectorDB already exists for {pdf_file} in {persist_dir}")

    print("\nAll PDF files processed!")
    return None


if __name__ == "__main__":
    # 执行手动上传数据函数
    upload_data_manually()
