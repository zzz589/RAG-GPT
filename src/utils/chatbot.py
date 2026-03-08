"""
聊天机器人核心逻辑

处理用户查询，从向量数据库检索相关内容，
使用火山引擎模型生成回答，并格式化参考资料
"""
import gradio as gr
import time
import requests  # HTTP 请求
import os
import glob  # 用于查找文件
from langchain.vectorstores import Chroma  # 向量数据库
from typing import List, Tuple
import re  # 正则表达式
import ast  # 抽象语法树
import html  # HTML 处理
from utils.load_config import LoadConfig  # 加载配置
from utils.query_rewrite import rewrite_query  # Query Rewrite模块
from utils.rerank import rerank_documents  # Rerank模块
from utils.hybrid_search import hybrid_search  # Hybrid Search模块


# 时间记录相关配置
TIME_LOG_DIR = "data/time_logs"  # 时间日志目录


def get_next_log_file_number() -> int:
    """
    获取下一个日志文件编号
    
    返回:
        int: 下一个可用的文件编号
    """
    # 确保目录存在
    os.makedirs(TIME_LOG_DIR, exist_ok=True)
    
    # 查找所有现有的时间日志文件
    existing_files = glob.glob(os.path.join(TIME_LOG_DIR, "time_log_*.txt"))
    
    if not existing_files:
        return 1
    
    # 提取所有编号
    numbers = []
    for file_path in existing_files:
        try:
            # 从文件名中提取编号
            filename = os.path.basename(file_path)
            # time_log_X.txt -> X
            number = int(filename.replace("time_log_", "").replace(".txt", ""))
            numbers.append(number)
        except ValueError:
            continue
    
    # 返回最大编号 + 1
    return max(numbers) + 1 if numbers else 1


def log_time_to_file(query: str, timings: dict):
    """
    将各阶段耗时记录到编号文件中
    
    参数:
        query: 用户查询
        timings: 各阶段耗时字典
    """
    # 获取下一个文件编号
    file_number = get_next_log_file_number()
    
    # 构建文件路径
    log_file_path = os.path.join(TIME_LOG_DIR, f"time_log_{file_number}.txt")
    
    # 构建日志内容
    log_content = []
    log_content.append(f"{'='*60}")
    log_content.append(f"查询编号: {file_number}")
    log_content.append(f"查询时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_content.append(f"用户查询: {query}")
    log_content.append(f"{'='*60}")
    log_content.append("")
    
    # 记录各阶段耗时
    log_content.append("各阶段耗时详情:")
    log_content.append("-" * 40)
    
    stage_names = {
        'query_rewrite': 'Query Rewrite',
        'retrieval': '向量检索',
        'hybrid_search': 'Hybrid Search',
        'rerank': 'Rerank',
        'llm_first_token': '后端首token时间',
        'frontend_first_token': '前端首token时间',
        'network_render': '网络+渲染延迟',
        'llm': 'LLM 生成总时间',
        'llm_answer': '流式传输时间',
        'total': '总耗时'
    }
    
    for key, name in stage_names.items():
        if key in timings:
            log_content.append(f"  {name}: {timings[key]:.2f} 秒")
    
    log_content.append("")
    log_content.append(f"{'='*60}")
    log_content.append("")
    
    # 写入文件
    try:
        with open(log_file_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(log_content))
        print(f"时间日志已保存到: {log_file_path}")
    except Exception as e:
        print(f"保存时间日志失败: {e}")

# 加载配置
APPCFG = LoadConfig()
URL = "https://github.com/Farzad-R/LLM-Zero-to-Hundred/tree/master/RAG-GPT"
hyperlink = f"[RAG-GPT user guideline]({URL})"

# 火山引擎 API 配置
VOLCENGINE_API_URL = "https://ark.cn-beijing.volces.com/api/v3/responses"
VOLCENGINE_API_KEY = "5b256546-ce3f-4d5f-aa34-fc321bd03978"  # 从环境变量获取 API key
VOLCENGINE_MODEL = "ep-20260303210926-224sq"  # 火山引擎模型 ID


class ChatBot:
    """
    聊天机器人类，具有文档检索和响应生成能力

    提供静态方法用于：
    1. 响应用户查询
    2. 处理反馈
    3. 清理和格式化检索到的文档参考
    """
    
    @staticmethod #类相关装饰器
    def respond(chatbot: List, message: str, data_type: str = "Preprocessed doc", temperature: float = 0.0):
        """
        生成对用户查询的响应，使用文档检索和语言模型完成

        参数:
            chatbot (List): 表示聊天机器人对话历史的列表
            message (str): 用户的查询
            data_type (str): 用于文档检索的数据类型
                - "Preprocessed doc": 预处理文档（包括新上传的文件）
                - "Upload doc: Process for RAG": 仅上传的文档
            temperature (float): 语言模型完成的温度参数
                - 0.0: 最保守，确定性最高
                - 1.0: 最创新，随机性最高

        返回:
            生成器: 逐段返回响应内容
        """
        # 记录开始时间
        start_time = time.time()
        # 初始化时间记录字典
        timings = {}
        print(f"\n========== 开始处理 ==========")
        print(f"开始时间: {time.strftime('%H:%M:%S', time.localtime(start_time))}")
        # 根据数据类型选择向量数据库
        # 记忆：使用最近的 Q&A 对
        chat_history = f"Chat history:\n {str(chatbot[-APPCFG.number_of_q_a_pairs:])}\n\n"
        if data_type == "Preprocessed doc":
            # 🧠 NOTE:
            # Chroma 是一个本地轻量级数据库
            # 1.存储embedding向量
            # 2.做相似度搜索
            # 3.支持本地持久化
            
            # 收集所有可用的向量数据库
            vectordbs = []
            
            # 1. 检查预处理文档的向量数据库是否存在
            if os.path.exists(APPCFG.persist_directory):
                # 获取所有子目录（每个文件一个目录）
                try:
                    all_items = os.listdir(APPCFG.persist_directory)
                    subdirs = [d for d in all_items 
                              if os.path.isdir(os.path.join(APPCFG.persist_directory, d))]
                    
                    print(f"调试：persist_directory = {APPCFG.persist_directory}")
                    print(f"调试：所有项目 = {all_items}")
                    print(f"调试：子目录数量 = {len(subdirs)}")
                    print(f"调试：子目录 = {subdirs}")
                    
                    if subdirs:
                        # 有子目录，加载所有子目录中的向量数据库
                        print(f"找到 {len(subdirs)} 个预处理文档的向量数据库目录:")
                        for subdir in subdirs:
                            print(f"- {subdir}")
                        
                        for subdir in subdirs:
                            persist_dir = os.path.join(APPCFG.persist_directory, subdir)
                            if os.path.exists(persist_dir):
                                print(f"加载预处理文档向量数据库: {persist_dir}")
                                vectordb = Chroma(
                                    persist_directory=persist_dir,
                                    embedding_function=APPCFG.embedding_model
                                )
                                vectordbs.append(vectordb)
                    else:
                        # 没有子目录，直接加载 persist_directory（兼容旧版本）
                        print(f"没有子目录，直接加载 persist_directory: {APPCFG.persist_directory}")
                        vectordb = Chroma(
                            persist_directory=APPCFG.persist_directory,
                            embedding_function=APPCFG.embedding_model
                        )
                        vectordbs.append(vectordb)
                except Exception as e:
                    print(f"加载向量数据库时出错: {e}")
            
            # 2. 检查上传文档的向量数据库是否存在
            if os.path.exists(APPCFG.custom_persist_directory):
                # 获取所有子目录（每个文件一个目录）
                subdirs = [d for d in os.listdir(APPCFG.custom_persist_directory) 
                          if os.path.isdir(os.path.join(APPCFG.custom_persist_directory, d))]
                
                print(f"找到 {len(subdirs)} 个上传文件的向量数据库目录:")
                for subdir in subdirs:
                    print(f"- {subdir}")
                
                for subdir in subdirs:
                    persist_dir = os.path.join(APPCFG.custom_persist_directory, subdir)
                    if os.path.exists(persist_dir):
                        print(f"加载上传文件向量数据库: {persist_dir}")
                        vectordb = Chroma(
                            persist_directory=persist_dir,
                            embedding_function=APPCFG.embedding_model
                        )
                        vectordbs.append(vectordb)
            
            # 3. 检查是否有可用的向量数据库
            if not vectordbs:
                chatbot.append(
                    (message, f"向量数据库不存在，请先运行upload_data_manually.py 预处理文档或上传文件。\n 若需进一步了解，请访问 {hyperlink}."))
                yield "", chatbot, None
                return
            
            print(f"共加载 {len(vectordbs)} 个向量数据库")
            
            # 使用Query Rewrite模块重写查询
            rewrite_start = time.time()
            search_query = rewrite_query(message, chat_history, APPCFG.number_of_q_a_pairs)
            rewrite_end = time.time()
            timings['query_rewrite'] = rewrite_end - rewrite_start
            print(f"重写后的查询: {search_query}")
            print(f"Query Rewrite 耗时: {timings['query_rewrite']:.2f} 秒")
            # 4. 从所有向量数据库中检索，使用 similarity_search_with_score 获取相似度分数
            retrieval_start = time.time()
            all_docs_with_score = []
            doc_ids = set()  # 存储已出现的文档ID，用于去重
            
            for i, vectordb in enumerate(vectordbs):
                print(f"从向量数据库 {i+1} 中检索...")
                # 使用 similarity_search_with_score 获取文档和相似度分数
                docs_with_score = vectordb.similarity_search_with_score(search_query, APPCFG.k)
                print(f"  检索到 {len(docs_with_score)} 个相关文档及其相似度分数")
                for j, (doc, score) in enumerate(docs_with_score):
                    print(f"    Doc {j+1}: score={score:.4f}, source={doc.metadata.get('file_name', doc.metadata.get('source', 'Unknown'))}")
                    # 用文档的唯一标识（比如source + page）去重
                    doc_id = doc.metadata.get("source", "") + str(doc.metadata.get("page", ""))
                    if doc_id not in doc_ids:
                        doc_ids.add(doc_id)
                        all_docs_with_score.append((doc, score))
            
            # 5. 按相似度分数排序（分数越低表示越相似，Chroma 使用 L2 距离）
            print(f"共检索到 {len(all_docs_with_score)} 个文档，按相似度排序")
            all_docs_with_score.sort(key=lambda x: x[1])  # 按分数升序排序（距离越小越相似）
            
            # 6. 过滤距离过大的文档（距离越小越相似）
            distance_threshold = 1.5  # 距离阈值
            filtered_docs = []
            for doc, distance in all_docs_with_score:
                if distance < distance_threshold:
                    filtered_docs.append((doc, distance))
            all_docs_with_score = filtered_docs
            print(f"向量检索过滤后文档数量: {len(all_docs_with_score)}")
            retrieval_end = time.time()
            timings['retrieval'] = retrieval_end - retrieval_start
            print(f"向量检索 耗时: {timings['retrieval']:.2f} 秒")
            
            # 如果没有文档，直接返回无法回答
            if not all_docs_with_score:
                chatbot.append((message, "无法根据资料回答"))
                yield "", chatbot, None
                return
            
            # 6. Hybrid Search 融合
            # 注意：Chroma返回的分数是距离，需要转换为相似度
            # 转换方法：将距离转换为相似度分数（越大越相似）
            vector_results = []
            for doc, distance in all_docs_with_score:
                # 将距离转换为相似度：1/(1+distance)
                similarity = 1.0 / (1.0 + distance)
                vector_results.append((doc, similarity))
            
            # 执行Hybrid Search
            hybrid_start = time.time()
            hybrid_results = hybrid_search(
                query=search_query,
                vector_results=vector_results,
                top_k=APPCFG.k,
                alpha=0.7,  # 70%向量 + 30%关键词
                score_threshold=0.3  # 融合分数阈值
            )
            hybrid_end = time.time()
            timings['hybrid_search'] = hybrid_end - hybrid_start
            print(f"Hybrid Search 耗时: {timings['hybrid_search']:.2f} 秒")
            
            # 7. 提取排序后的文档对象
            docs = [doc for doc, score in hybrid_results]
            
            # 8. Rerank重排序
            rerank_config = getattr(APPCFG, 'rerank_config', {})
            if rerank_config.get('enabled', False):
                rerank_start = time.time()
                docs = rerank_documents(
                    query=search_query,
                    documents=docs,
                    top_n=rerank_config.get('top_n', 5),
                    rerank_model=rerank_config.get('model', 'bge'),
                    api_key=rerank_config.get('cohere_api_key', ''),
                    score_threshold=-12.0  # BGE分数阈值
                )
                # rerank返回的是(doc, score)元组列表，提取文档
                docs = [doc for doc, score in docs]
                rerank_end = time.time()
                timings['rerank'] = rerank_end - rerank_start
                print(f"Rerank 耗时: {timings['rerank']:.2f} 秒")
            else:
                # 未启用rerank，取前k个
                docs = docs[:APPCFG.k]
            
            print(f"最终使用的文档数量: {len(docs)}")

        elif data_type == "Upload doc: Process for RAG":
            if os.path.exists(APPCFG.custom_persist_directory):
                # 获取所有子目录（每个文件一个目录）
                subdirs = [d for d in os.listdir(APPCFG.custom_persist_directory) 
                          if os.path.isdir(os.path.join(APPCFG.custom_persist_directory, d))]
                
                print(f"找到 {len(subdirs)} 个上传文件的向量数据库目录:")
                for subdir in subdirs:
                    print(f"- {subdir}")
                
                if subdirs:
                    # 加载所有上传文件的向量数据库
                    vectordbs = []
                    for subdir in subdirs:
                        persist_dir = os.path.join(APPCFG.custom_persist_directory, subdir)
                        if os.path.exists(persist_dir):
                            print(f"加载向量数据库: {persist_dir}")
                            vectordb = Chroma(
                                persist_directory=persist_dir,
                                embedding_function=APPCFG.embedding_model
                            )
                            vectordbs.append(vectordb)
                    
                    if vectordbs:
                        print(f"成功加载 {len(vectordbs)} 个向量数据库")
                        
                        # 使用Query Rewrite模块重写查询
                        search_query = rewrite_query(message, chat_history, APPCFG.number_of_q_a_pairs)
                        print(f"重写后的查询: {search_query}")
                        
                        # 从所有向量数据库中检索，使用 similarity_search_with_score 获取相似度分数
                        all_docs_with_score = []
                        doc_ids = set()  # 存储已出现的文档ID，用于去重
                        
                        for i, vectordb in enumerate(vectordbs):
                            print(f"从向量数据库 {i+1} 中检索...")
                            # 使用 similarity_search_with_score 获取文档和相似度分数
                            docs_with_score = vectordb.similarity_search_with_score(search_query, k=APPCFG.k)
                            print(f"  检索到 {len(docs_with_score)} 个相关文档及其相似度分数")
                            for j, (doc, score) in enumerate(docs_with_score):
                                print(f"    Doc {j+1}: score={score:.4f}, source={doc.metadata.get('file_name', doc.metadata.get('source', 'Unknown'))}")
                                # 用文档的唯一标识（比如source + page）去重
                                doc_id = doc.metadata.get("source", "") + str(doc.metadata.get("page", ""))
                                if doc_id not in doc_ids:
                                    doc_ids.add(doc_id)
                                    all_docs_with_score.append((doc, score))
                        
                        # 按相似度分数排序（分数越低表示越相似，Chroma 使用 L2 距离）
                        print(f"共检索到 {len(all_docs_with_score)} 个文档，按相似度排序")
                        all_docs_with_score.sort(key=lambda x: x[1])  # 按分数升序排序（距离越小越相似）
                        
                        # 过滤距离过大的文档（距离越小越相似）
                        distance_threshold = 1.5  # 距离阈值
                        filtered_docs = []
                        for doc, distance in all_docs_with_score:
                            if distance < distance_threshold:
                                filtered_docs.append((doc, distance))
                        all_docs_with_score = filtered_docs
                        print(f"向量检索过滤后文档数量: {len(all_docs_with_score)}")
                        
                        # 如果没有文档，直接返回无法回答
                        if not all_docs_with_score:
                            chatbot.append([message, "无法根据资料回答"])
                            yield "", chatbot, None
                            return
                        
                        # Hybrid Search 融合
                        # 注意：Chroma返回的分数是距离，需要转换为相似度
                        # 转换方法：将距离转换为相似度分数（越大越相似）
                        vector_results = []
                        for doc, distance in all_docs_with_score:
                            # 将距离转换为相似度：1/(1+distance)
                            similarity = 1.0 / (1.0 + distance)
                            vector_results.append((doc, similarity))
                        
                        # 执行Hybrid Search
                        hybrid_results = hybrid_search(
                            query=search_query,
                            vector_results=vector_results,
                            top_k=APPCFG.k,
                            alpha=0.7,  # 70%向量 + 30%关键词
                            score_threshold=0.3  # 融合分数阈值
                        )
                        
                        # 提取排序后的文档对象
                        docs = [doc for doc, score in hybrid_results]
                        
                        # Rerank重排序
                        rerank_config = getattr(APPCFG, 'rerank_config', {})
                        if rerank_config.get('enabled', False):
                            # CPU环境下，先截断文档数量以减少计算时间
                            max_docs_for_rerank = 10  # 最多只rerank前10个文档
                            if len(docs) > max_docs_for_rerank:
                                print(f"文档数量过多({len(docs)}个)，只rerank前{max_docs_for_rerank}个")
                                docs = docs[:max_docs_for_rerank]
                            
                            docs = rerank_documents(
                                query=search_query,
                                documents=docs,
                                top_n=rerank_config.get('top_n', 5),
                                rerank_model=rerank_config.get('model', 'bge'),
                                api_key=rerank_config.get('cohere_api_key', ''),
                                score_threshold=-12.0  # BGE分数阈值
                            )
                            # rerank返回的是(doc, score)元组列表，提取文档
                            docs = [doc for doc, score in docs]
                        else:
                            # 未启用rerank，取前k个
                            docs = docs[:APPCFG.k]
                        
                        print(f"最终使用的文档数量: {len(docs)}")
                    else:
                        chatbot.append(
                            [message, f"没有找到上传文件的向量数据库，请先上传文件。\n 若需进一步了解，请访问 {hyperlink}."])
                        yield "", chatbot, None
                        return
                else:
                    chatbot.append(
                        [message, f"没有找到上传文件的向量数据库，请先上传文件。\n 若需进一步了解，请访问 {hyperlink}."])
                    yield "", chatbot, None
                    return
            else:
                # 没有上传文件，提示用户上传
                chatbot.append(
                    [message, f"请先上传文件，再进行查询。\n 若需进一步了解，请访问 {hyperlink}."])
                yield "", chatbot, None
                return

        # 构建提示信息
        question = "# User new question:\n" + message
        # 获取两个版本的参考资料：一个用于UI显示，一个用于构建prompt
        ui_references, prompt_references = ChatBot.clean_references(docs)  # 清理和格式化参考资料

        # # 记忆：使用最近的 Q&A 对
        # chat_history = f"Chat history:\n {str(chatbot[-APPCFG.number_of_q_a_pairs:])}\n\n"

        # 构建完整提示
        prompt = f"{chat_history}{prompt_references}{question}"
        print("========================")
        print("chat history:")  # 调试输出
        print(chat_history)  # 调试输出
        # print("retrieved content (for prompt):")  # 调试输出
        # print(prompt_references)  # 调试输出
        print("question:")  # 调试输出
        print(question)  # 调试输出

        # 调用火山引擎 API 生成响应
        llm_start = time.time()
        llm_first_token_time = None  # 记录后端第一个token的时间
        frontend_first_token_time = None  # 记录前端开始回答的时间（第一次yield）
        headers = {
            "Authorization": f"Bearer {VOLCENGINE_API_KEY}",
            "Content-Type": "application/json"
        }

        data = {
            "model": VOLCENGINE_MODEL,
            "stream": True,  # 流式响应
            "input": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": APPCFG.llm_system_role
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt
                        }
                    ]
                }
            ]
        }

        try:
            # 流式请求
            response = requests.post(VOLCENGINE_API_URL, headers=headers, json=data, stream=True)
            response.raise_for_status()
            
            # 处理流式响应（正确处理SSE格式）
            response_text = ""
            # 添加用户消息到chatbot
            chatbot.append([message, ""])
            
            # print("[调试1-LLM生成内容]")
            llm_content_received = False
            
            # 正确处理SSE格式
            buffer = ""
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    # 解码chunk
                    chunk_str = chunk.decode("utf-8", errors="ignore")
                    # print(f"[调试-原始chunk] {chunk_str}")
                    buffer += chunk_str
                    
                    # 按\n分割，处理SSE消息
                    while '\n\n' in buffer:
                        # 找到消息结束的位置
                        message_end = buffer.find('\n\n')
                        if message_end == -1:
                            break
                        
                        # 提取完整的SSE消息
                        sse_message = buffer[:message_end]
                        buffer = buffer[message_end+2:]
                        
                        # print(f"[调试-SSE消息] {sse_message}")
                        
                        # 处理SSE消息
                        for line in sse_message.split('\n'):
                            line = line.strip()
                            if line.startswith('data: '):
                                sse_data = line[6:].strip()
                                if sse_data == '[DONE]':
                                    # print("[调试-收到DONE]")
                                    break
                                try:
                                    import json
                                    chunk_data = json.loads(sse_data)
                                    # print(f"[调试-JSON解析成功] {json.dumps(chunk_data, ensure_ascii=False)[:200]}...")
                                    
                                    # 同时处理 delta 和 done 事件
                                    event_type = chunk_data.get("type")
                                    
                                    # token streaming
                                    if event_type == "response.output_text.delta":
                                        token = chunk_data.get("delta", "")
                                        if token:
                                            # 记录后端第一个token的时间
                                            if llm_first_token_time is None:
                                                llm_first_token_time = time.time()
                                                backend_first_token_latency = llm_first_token_time - llm_start
                                                print(f"[调试-后端首token] 耗时: {backend_first_token_latency:.2f} 秒")
                                            
                                            llm_content_received = True
                                            response_text += token
                                            # 更新聊天历史
                                            chatbot[-1] = [message, response_text]
                                            
                                            # 记录前端开始回答的时间（第一次yield）
                                            if frontend_first_token_time is None:
                                                frontend_first_token_time = time.time()
                                                frontend_first_token_latency = frontend_first_token_time - llm_start
                                                network_render_latency = frontend_first_token_time - llm_first_token_time
                                                print(f"[调试-前端首token] 耗时: {frontend_first_token_latency:.2f} 秒")
                                                print(f"[调试-网络+渲染延迟] 耗时: {network_render_latency:.2f} 秒")
                                            
                                            # 实时yield更新
                                            yield "", chatbot, ui_references
                                    
                                    # 整段返回
                                    elif event_type == "response.output_text.done":
                                        text = chunk_data.get("text", "")
                                        if text:
                                            # 记录第一个token的时间（如果还没收到delta事件）
                                            if llm_first_token_time is None:
                                                llm_first_token_time = time.time()
                                                print(f"[调试-首token时间] LLM开始到首token耗时: {llm_first_token_time - llm_start:.2f} 秒")
                                            # print(f"[调试1-LLM生成内容] 收到文本(done): {text[:50]}...")
                                            llm_content_received = True
                                            response_text = text  # 使用完整文本替换
                                            # 更新聊天历史
                                            chatbot[-1] = [message, response_text]
                                            # 实时yield更新
                                            # print(f"[调试3-yield返回数据] 即将yield: {response_text[:50]}...")
                                            yield "", chatbot, ui_references
                                except json.JSONDecodeError as e:
                                    print(f"[调试-JSON解析错误] {e}")
                                    print(f"[调试-错误的SSE数据] {sse_data}")

            print("[调试1-LLM生成内容] 最终response_text:")  # 调试输出
            print(response_text)  # 调试输出
            print(f"[调试1-LLM生成内容] 是否收到内容: {llm_content_received}")
            print(f"[调试2-respond函数拿到内容] 内容长度: {len(response_text)}")

        except requests.exceptions.RequestException as e:
            print(f"API 调用错误: {e}")
            error_message = f"API 调用失败: {str(e)}"
            chatbot.append([message, error_message])
            print(f"[调试2-respond函数拿到内容] 错误信息: {error_message}")
            print(f"[调试3-yield返回数据] 即将yield错误信息")
            yield "", chatbot, ui_references
            return
        
        llm_end = time.time()
        timings['llm'] = llm_end - llm_start
        
        print("\n========== 时间统计 ==========")
        if llm_first_token_time is not None:
            # 后端时间统计
            timings['llm_first_token'] = llm_first_token_time - llm_start
            print(f"1. 后端首token时间: {timings['llm_first_token']:.2f} 秒 (LLM开始→API收到首token)")
        
        if frontend_first_token_time is not None:
            # 前端时间统计
            timings['frontend_first_token'] = frontend_first_token_time - llm_start
            timings['network_render'] = frontend_first_token_time - llm_first_token_time
            print(f"2. 前端首token时间: {timings['frontend_first_token']:.2f} 秒 (LLM开始→用户看到首字)")
            print(f"3. 网络+渲染延迟: {timings['network_render']:.2f} 秒 (后端→前端的时间差)")
        
        print(f"4. LLM生成总时间: {timings['llm']:.2f} 秒 (LLM开始→生成完毕)")
        
        if llm_first_token_time is not None:
            llm_answer_time = llm_end - llm_first_token_time
            timings['llm_answer'] = llm_answer_time
            print(f"5. 流式传输时间: {llm_answer_time:.2f} 秒 (首token→生成完毕)")
        print("==============================\n")

        time.sleep(2)  # 防止 API 调用过快
        
        # 计算总耗时
        end_time = time.time()
        timings['total'] = end_time - start_time
        print(f"\n========== 处理完成 ==========")
        print(f"结束时间: {time.strftime('%H:%M:%S', time.localtime(end_time))}")
        print(f"总耗时: {timings['total']:.2f} 秒")
        print(f"=======================")
        
        # 将时间记录保存到文件
        log_time_to_file(message, timings)

        # 最后一次yield，确保返回最终状态
        print(f"[调试3-yield返回数据] 最后一次yield: {response_text[:50]}...")
        yield "", chatbot, ui_references

    @staticmethod
    def clean_references(documents: List) -> tuple:
        """
        清理和格式化从检索文档中提取的参考资料

        参数:
            documents (List): 要清理的文档对象列表

        返回:
            tuple: (ui_references, prompt_references)
                - ui_references: 用于UI显示的参考资料（只包含文档名）
                - prompt_references: 用于构建prompt的参考资料（包含文档内容）
        """
        # 实现清理逻辑
        ui_references = []  # 用于UI显示，只包含文档名
        prompt_references = []  # 用于构建prompt，包含文档内容
        
        # 获取唯一的来源文件名
        sources = set()
        for doc in documents:
            # 优先使用 file_name 字段，其次使用 source 字段
            source = doc.metadata.get('file_name', doc.metadata.get('source', 'Unknown'))
            sources.add(source)
        
        # 构建UI参考资料（只包含文档名）
        for i, source in enumerate(sources, 1):
            ui_references.append(f"# Reference {i}:\nSource: {source}")
        
        # 构建prompt参考资料（包含文档内容）
        for i, doc in enumerate(documents, 1):
            # 优先使用 file_name 字段，其次使用 source 字段
            source = doc.metadata.get('file_name', doc.metadata.get('source', 'Unknown'))
            # 获取文档内容
            content = doc.page_content
            prompt_references.append(f"# Reference {i}:\nSource: {source}\n\n{content}")
        
        return "\n\n".join(ui_references), "\n\n".join(prompt_references)

    @staticmethod
    def vote(data: gr.LikeData):
        """
        处理用户反馈（点赞/点踩）

        参数:
            data (gr.LikeData): Gradio 的反馈数据
        """
        if data.liked:
            print("用户点赞了回答")
        else:
            print("用户点踩了回答")
