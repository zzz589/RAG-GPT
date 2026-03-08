"""
文件上传处理

处理用户上传的文件，根据选择的模式进行相应处理：
1. 处理为 RAG 向量数据库（保存在 processed 目录）
2. 生成文档摘要
3. Preprocessed doc 模式下上传文件（复制到 docs_2 目录，向量数据库保存在 processed 目录）
"""
from utils.prepare_vectordb import PrepareVectorDB  # 向量数据库准备
from typing import List, Tuple
from utils.load_config import LoadConfig  # 加载配置
from utils.summarizer import Summarizer  # 文档摘要
import os  # 操作系统功能
import shutil  # 文件复制操作
import time  # 时间处理
from pyprojroot import here  # 项目根目录
from langchain.document_loaders import PyPDFLoader  # PDF 加载器

# 加载配置
APPCFG = LoadConfig()


def is_pdf_empty(file_path: str) -> bool:
    """
    检查 PDF 文件内容是否为空

    参数:
        file_path: PDF 文件路径

    返回:
        bool: 如果 PDF 内容为空返回 True，否则返回 False
    """
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        if not documents:
            return True
        total_text = ""
        for doc in documents:
            total_text += doc.page_content
        if not total_text.strip():
            return True
        return False
    except Exception as e:
        print(f"检查 PDF 内容失败: {e}")
        return False


class UploadFile:
    """
    文件上传处理工具类

    提供静态方法用于：
    1. 检查目录
    2. 处理上传的文件
    3. 准备向量数据库
    4. 生成文档摘要
    """

    @staticmethod
    def process_uploaded_files(files_dir: List, chatbot: List, rag_with_dropdown: str) -> Tuple:
        """
        处理上传的文件，根据选择的模式进行相应处理

        参数:
            files_dir (List): 上传文件的路径列表
            chatbot (List): 聊天机器人对话历史
            rag_with_dropdown (str): RAG 模式选择
                - "Preprocessed doc": 预处理文档（也可以上传文件）
                - "Upload doc: Process for RAG": 处理为 RAG 向量数据库
                - "Upload doc: Give Full summary": 生成文档摘要

        返回:
            Tuple: 包含空字符串和更新后的聊天机器人实例
        """
        print("files_dir:")  # 调试输出
        print(files_dir)  # 调试输出
        print("rag_with_dropdown:")  # 调试输出
        print(rag_with_dropdown)  # 调试输出
        
        # Preprocessed doc 模式：上传文件到 docs_2 目录，向量数据库保存到 processed 目录
        if rag_with_dropdown == "Preprocessed doc":
            for file_path in files_dir:
                if file_path.lower().endswith('.pdf'):
                    # 获取文件名（不含扩展名）
                    file_name = os.path.splitext(os.path.basename(file_path))[0]
                    # 目标文件路径（保存在 docs_2 目录）
                    target_file_path = os.path.join(APPCFG.data_directory_2, os.path.basename(file_path))
                    # 转换为绝对路径
                    target_file_path = str(here(target_file_path))
                    
                    # docs 目录路径
                    docs_file_path = os.path.join(APPCFG.data_directory, os.path.basename(file_path))
                    # 转换为绝对路径
                    docs_file_path = str(here(docs_file_path))
                    
                    try:
                        # 检查源文件状态
                        if not os.path.exists(file_path):
                            print(f"错误：源文件不存在: {file_path}")
                            chatbot.append((" ", f"处理文件 {os.path.basename(file_path)} 失败: 源文件不存在"))
                            continue
                        
                        source_size = os.path.getsize(file_path)
                        if source_size == 0:
                            print(f"错误：源文件为空: {file_path}")
                            chatbot.append((" ", f"上传的文件 {os.path.basename(file_path)} 为空，请上传非空文件"))
                            continue
                        
                        print(f"源文件大小: {source_size} 字节")
                        print(f"检查 PDF 内容是否为空...")
                        if is_pdf_empty(file_path):
                            print(f"错误：PDF 内容为空: {file_path}")
                            chatbot.append((" ", f"上传的文件 {os.path.basename(file_path)} 内容为空，请上传非空白PDF文件"))
                            continue
                        print(f"PDF 内容检查通过")
                        
                        # 检查文件是否已存在于 docs 或 docs_2 目录
                        file_exists = False
                        if os.path.exists(docs_file_path) and os.path.getsize(docs_file_path) > 0:
                            print(f"文件已存在于 docs 目录: {docs_file_path}")
                            chatbot.append((" ", f"文件 {os.path.basename(file_path)} 已存在于 docs 目录，跳过处理"))
                            file_exists = True
                        elif os.path.exists(target_file_path) and os.path.getsize(target_file_path) > 0:
                            print(f"文件已存在于 docs_2 目录: {target_file_path}")
                            chatbot.append((" ", f"文件 {os.path.basename(file_path)} 已存在于 docs_2 目录，跳过处理"))
                            file_exists = True
                        
                        if file_exists:
                            continue
                        
                        # 确保目标目录存在
                        os.makedirs(os.path.dirname(target_file_path), exist_ok=True)
                        
                        # 立即复制文件（在临时文件被删除前）
                        print(f"开始复制文件: {file_path} -> {target_file_path}")
                        shutil.copy2(file_path, target_file_path)
                        print(f"文件已复制到: {target_file_path}")
                        
                        # 验证复制后的文件
                        time.sleep(0.1)  # 确保文件操作完成
                        if not os.path.exists(target_file_path):
                            print(f"错误：文件复制失败，目标文件不存在: {target_file_path}")
                            chatbot.append((" ", f"处理文件 {os.path.basename(file_path)} 失败: 文件复制失败"))
                            continue
                        
                        target_size = os.path.getsize(target_file_path)
                        if target_size == 0:
                            print(f"错误：文件复制后为空: {target_file_path}")
                            chatbot.append((" ", f"处理文件 {os.path.basename(file_path)} 失败: 文件复制后为空"))
                            continue
                        if target_size != source_size:
                            print(f"警告：文件大小不一致，源文件: {source_size} 字节，目标文件: {target_size} 字节")
                        else:
                            print(f"文件复制成功，大小: {target_size} 字节")
                        
                        # 创建以文件名为基础的向量数据库目录
                        persist_dir = os.path.join(APPCFG.persist_directory, file_name)
                        # 转换为绝对路径
                        persist_dir = str(here(persist_dir))
                        
                        # 确保向量数据库目录存在
                        os.makedirs(persist_dir, exist_ok=True)
                        
                        # 创建向量数据库准备实例
                        prepare_vectordb_instance = PrepareVectorDB(
                            data_directory=[target_file_path],  # 使用 docs_2 目录中的文件
                            persist_directory=persist_dir,  # 保存到 processed 目录
                            embedding_model_engine=APPCFG.embedding_model_engine,  # 嵌入模型引擎
                            chunk_size=APPCFG.chunk_size,  # 文档分块大小
                            chunk_overlap=APPCFG.chunk_overlap  # 分块重叠大小
                        )
                        # 准备并保存向量数据库
                        prepare_vectordb_instance.prepare_and_save_vectordb()
                        # 向聊天历史添加消息
                        chatbot.append((" ", f"上传的文件 {os.path.basename(file_path)} 已保存到 docs_2 目录，向量数据库已保存到 processed 目录"))
                    except Exception as e:
                        print(f"处理文件失败: {e}")
                        chatbot.append((" ", f"处理文件 {os.path.basename(file_path)} 失败: {str(e)}"))
        
        # Upload doc: Process for RAG 模式：处理为 RAG 向量数据库
        elif rag_with_dropdown == "Upload doc: Process for RAG":
            for file_path in files_dir:
                if file_path.lower().endswith('.pdf'):
                    # 获取文件名（不含扩展名）
                    file_name = os.path.splitext(os.path.basename(file_path))[0]
                    
                    try:
                        # 检查源文件状态
                        if not os.path.exists(file_path):
                            print(f"错误：源文件不存在: {file_path}")
                            chatbot.append((" ", f"处理文件 {os.path.basename(file_path)} 失败: 源文件不存在"))
                            continue
                        
                        source_size = os.path.getsize(file_path)
                        if source_size == 0:
                            print(f"错误：源文件为空: {file_path}")
                            chatbot.append((" ", f"上传的文件 {os.path.basename(file_path)} 为空，请上传非空文件"))
                            continue
                        
                        print(f"源文件大小: {source_size} 字节")
                        print(f"检查 PDF 内容是否为空...")
                        if is_pdf_empty(file_path):
                            print(f"错误：PDF 内容为空: {file_path}")
                            chatbot.append((" ", f"上传的文件 {os.path.basename(file_path)} 内容为空，请上传非空白PDF文件"))
                            continue
                        print(f"PDF 内容检查通过")
                        
                        # 创建以文件名为基础的向量数据库目录
                        persist_dir = os.path.join(APPCFG.custom_persist_directory, file_name)
                        # 转换为绝对路径
                        persist_dir = str(here(persist_dir))
                        
                        # 确保向量数据库目录存在
                        os.makedirs(persist_dir, exist_ok=True)
                        
                        # 创建向量数据库准备实例
                        prepare_vectordb_instance = PrepareVectorDB(
                            data_directory=[file_path],  # 当前文件
                            persist_directory=persist_dir,  # 以文件名为目录
                            embedding_model_engine=APPCFG.embedding_model_engine,  # 嵌入模型引擎
                            chunk_size=APPCFG.chunk_size,  # 文档分块大小
                            chunk_overlap=APPCFG.chunk_overlap  # 分块重叠大小
                        )
                        # 准备并保存向量数据库
                        prepare_vectordb_instance.prepare_and_save_vectordb()
                        # 向聊天历史添加消息
                        chatbot.append((" ", f"上传的文件 {os.path.basename(file_path)} 已处理为 RAG 向量数据库"))
                    except Exception as e:
                        print(f"处理文件失败: {e}")
                        chatbot.append((" ", f"处理文件 {os.path.basename(file_path)} 失败: {str(e)}"))
        
        # Upload doc: Give Full summary 模式：生成文档摘要
        elif rag_with_dropdown == "Upload doc: Give Full summary":
            if files_dir:
                # 生成 PDF 文档摘要
                file_path = files_dir[0]
                file_name = os.path.basename(file_path)
                
                try:
                    # 检查源文件状态
                    if not os.path.exists(file_path):
                        print(f"错误：源文件不存在: {file_path}")
                        chatbot.append((" ", f"处理文件 {file_name} 失败: 源文件不存在"))
                    else:
                        source_size = os.path.getsize(file_path)
                        if source_size == 0:
                            print(f"错误：源文件为空: {file_path}")
                            chatbot.append((" ", f"上传的文件 {file_name} 为空，请上传非空文件"))
                        else:
                            print(f"源文件大小: {source_size} 字节")
                            print(f"检查 PDF 内容是否为空...")
                            if is_pdf_empty(file_path):
                                print(f"错误：PDF 内容为空: {file_path}")
                                chatbot.append((" ", f"上传的文件 {file_name} 内容为空，请上传非空白PDF文件"))
                            else:
                                print(f"PDF 内容检查通过")
                                final_summary = Summarizer.summarize_the_pdf(
                                    file_dir=file_path,  # 上传的第一个文件
                                    max_final_token=APPCFG.max_final_token,  # 最终摘要最大 token 数
                                    token_threshold=APPCFG.token_threshold,  # token 阈值
                                    gpt_model=APPCFG.llm_engine,  # 语言模型
                                    temperature=APPCFG.temperature,  # 温度参数
                                    summarizer_llm_system_role=APPCFG.summarizer_llm_system_role,  # 摘要器系统角色
                                    final_summarizer_llm_system_role=APPCFG.final_summarizer_llm_system_role,  # 最终摘要器系统角色
                                    character_overlap=APPCFG.character_overlap  # 页面间字符重叠
                                )
                                # 向聊天历史添加摘要
                                chatbot.append((" ", f"文件 {file_name} 的摘要：\n{final_summary}"))
                except Exception as e:
                    print(f"处理文件失败: {e}")
                    chatbot.append((" ", f"处理文件 {file_name} 失败: {str(e)}"))
        
        # 未选择正确的模式
        else:
            chatbot.append((" ", "请选择正确的处理模式"))
        
        return "", chatbot
