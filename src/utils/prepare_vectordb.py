"""
向量数据库准备

加载文档，分割成块，使用嵌入模型创建向量数据库
"""
from langchain.vectorstores import Chroma  # 向量数据库
from langchain.document_loaders import PyPDFLoader  # PDF 加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 文本分割器
import os
from typing import List


class PrepareVectorDB:
    """
    向量数据库准备类，创建和保存向量数据库

    该类简化了以下流程：
    1. 加载文档
    2. 将文档分割成块
    3. 使用嵌入模型创建向量数据库
    4. 保存向量数据库

    参数:
        data_directory (str or List[str]): 包含文档的目录或目录列表
        persist_directory (str): 保存向量数据库的目录
        embedding_model_engine (str): 嵌入模型引擎
        chunk_size (int): 文档处理的块大小
        chunk_overlap (int): 块之间的重叠大小
    """

    def __init__(
            self,
            data_directory: str,
            persist_directory: str,
            embedding_model_engine: str,
            chunk_size: int,
            chunk_overlap: int
    ) -> None:
        """
        初始化 PrepareVectorDB 实例

        参数:
            data_directory (str or List[str]): 包含文档的目录或目录列表
            persist_directory (str): 保存向量数据库的目录
            embedding_model_engine (str): 嵌入模型引擎
            chunk_size (int): 文档处理的块大小
            chunk_overlap (int): 块之间的重叠大小
        """
        # 嵌入模型引擎
        self.embedding_model_engine = embedding_model_engine
        
        # 初始化文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,  # 块大小
            chunk_overlap=chunk_overlap,  # 块重叠大小
            separators=["\n\n", "\n", " ", ""]  # 分割符优先级
        )
        """其他选项: CharacterTextSplitter, TokenTextSplitter 等"""
        
        # 数据目录
        self.data_directory = data_directory
        # 向量数据库保存目录
        self.persist_directory = persist_directory
        # 嵌入模型实例
        if self.embedding_model_engine == "BAAI/bge-small-zh-v1.5":
            from langchain_community.embeddings import SentenceTransformerEmbeddings
            self.embedding = SentenceTransformerEmbeddings(model_name=self.embedding_model_engine)
        else:
            from langchain.embeddings.openai import OpenAIEmbeddings
            self.embedding = OpenAIEmbeddings()

    def __load_all_documents(self) -> List:
        """
        从指定目录或目录列表加载所有文档

        返回:
            List: 加载的文档列表
        """
        doc_counter = 0  # 文档计数器
        
        # 处理用户上传的文件列表
        if isinstance(self.data_directory, list):
            print("Loading the uploaded documents from ", self.data_directory, "...")
            docs = []
            for doc_dir in self.data_directory:
                # 只处理 PDF 文件
                if doc_dir.lower().endswith('.pdf'):
                    try:
                        # 加载文档
                        loaded_docs = PyPDFLoader(doc_dir).load()
                        # 添加文件名到元数据（不覆盖原始 source）
                        file_name = os.path.basename(doc_dir)
                        for doc in loaded_docs:
                            doc.metadata['file_name'] = file_name
                        docs.extend(loaded_docs)
                        doc_counter += 1
                    except Exception as e:
                        print(f"Warning: Failed to load {doc_dir}: {e}")
            print("Number of loaded documents:", doc_counter)
            print("Number of pages:", len(docs), "\n\n")
        # 处理目录中的文件
        else:
            print("Loading documents manually from ", self.data_directory, "...")
            document_list = os.listdir(self.data_directory)
            docs = []
            for doc_name in document_list:
                # 只处理 PDF 文件
                if doc_name.lower().endswith('.pdf'):
                    try:
                        doc_path = os.path.join(self.data_directory, doc_name)
                        # 加载文档
                        loaded_docs = PyPDFLoader(doc_path).load()
                        # 添加文件名到元数据
                        for doc in loaded_docs:
                            doc.metadata['file_name'] = doc_name
                        docs.extend(loaded_docs)
                        doc_counter += 1
                    except Exception as e:
                        print(f"Warning: Failed to load {doc_name}: {e}")
            print("Number of loaded documents:", doc_counter)
            print("Number of pages:", len(docs), "\n\n")

        return docs

    def __chunk_documents(self, docs: List) -> List:
        """
        使用指定的文本分割器分割加载的文档

        参数:
            docs (List): 加载的文档列表

        返回:
            List: 分割后的文档块列表
        """
        print("Chunking documents...")
        chunked_documents = self.text_splitter.split_documents(docs)
        print("Number of chunks:", len(chunked_documents), "\n\n")
        return chunked_documents

    def prepare_and_save_vectordb(self):
        """
        加载、分割文档，使用嵌入模型创建向量数据库并保存

        返回:
            Chroma: 创建的向量数据库
        """
        # 加载文档
        docs = self.__load_all_documents()
        # 分割文档
        chunked_documents = self.__chunk_documents(docs)
        # 创建向量数据库
        print("Preparing vectordb...")
        vectordb = Chroma.from_documents( # 创建向量数据库
            documents=chunked_documents,  # 分割后的文档块
            embedding=self.embedding,  # 嵌入模型
            persist_directory=self.persist_directory  # 保存目录
        )
        print("VectorDB is created and saved.")
        print("Number of vectors in vectordb:",
              vectordb._collection.count(), "\n\n")
        return vectordb
