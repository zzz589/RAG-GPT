# RAG-GPT 项目说明
## RAG-GPT 系统架构图

### 1、整体架构

![alt text](images/system_architecture.png)


### 2、核心数据流

![alt text](images/dataflow.png)

### 3、模块依赖关系

![alt text](images/dependence.png)
## 项目简介
RAG-GPT 是一个基于检索增强生成（RAG）技术的智能聊天机器人，能够基于上传的 PDF 文档进行问答。

## 主要功能

### 1. 多模式支持
- **Preprocessed doc**：使用预处理文档库，也支持上传新文件，且不易失
- **Upload doc: Process for RAG**：实时上传并处理文档用于问答
- **Upload doc: Give Full summary**：生成文档完整摘要

### 2. 文档管理
- 上传的 PDF 文件自动保存到 `data/docs2` 目录
- 向量数据库保存在 `data/vectordb/processed` 目录（预处理文档）和 `data/vectordb/uploaded` 目录（上传文档）
- 每个 PDF 文件对应一个独立的向量数据库目录，以文件名命名
- 重启网站时，所有文件和向量数据库都会保留，不会丢失数据

### 3. 智能检索
- 使用 `similarity_search_with_score` 获取真实的相似度分数
- 基于相似度分数排序，确保返回最相关的文档
- 实现文档去重功能，避免重复内容
- 支持从多个向量数据库中检索，综合所有相关内容

### 4. 技术特点
- **嵌入模型**：BAAI/bge-small-zh-v1.5，用于将文本转换为向量表示
- **对话模型**：deepseek-v3.2-251201
- **向量数据库**：Chroma，轻量级本地向量数据库
- **前端界面**：Gradio，提供交互式 Web 界面

## 安装与运行

### 1. 安装依赖
确保你已安装所有必要的 Python 库。你可以使用以下命令安装它们：

```
pip install -r requirements.txt
```

### 2. 模型相关配置
- `.env` 提供 API 凭证
- `app_config.yml` 提供应用配置
- `load_configs.py` 是配置加载器，将两者结合起来供应用使用

### 3. 启动主应用
在第一个终端中运行：

```
python src\serve.py
```
这将启动一个本地 HTTP 服务器，用于访问上传的 PDF 文件。

在第二个终端中运行：

```
python src\raggpt_app.py
```
这将启动 Gradio 界面，你可以通过浏览器访问（通常是 http://127.0.0.1:7860 ）。

## 使用方法

### 1. 预处理文档
1. 将 PDF 文件放入 `data/docs` 目录
2. 运行 `python src/upload_data_manually.py` 预处理文档
3. 在 Gradio 界面中选择 "Preprocessed doc" 模式进行查询

### 2. 上传文档
1. 在 Gradio 界面中选择相应模式：
   - "Preprocessed doc"：上传文件到 `docs2` 目录，向量数据库保存在 `processed` 目录
   - "Upload doc: Process for RAG"：上传文件到临时目录，向量数据库保存在 `uploaded` 目录
   - "Upload doc: Give Full summary"：生成文档摘要
2. 点击 "📁 Upload PDF or doc files" 按钮上传文件
3. 等待文件处理完成后，输入问题进行查询

### 3. 查看参考资料
- 点击 "Show References" 按钮可以查看检索到的文档来源
- 参考资料中显示文档的文件名，便于识别来源

## 目录结构

```
data/
├── docs2/                          # PDF 文件存储目录（重启不会删除）
│   └── [新上传的文件].pdf
└──docs/                            # 需运行 python src/upload_data_manually.py 预处理文档
|   └── [预处理的文件].pdf
└── vectordb/
    ├── processed/                  # 预处理文档的向量数据库（重启不会删除）
    │   ├── chroma/
    │   │   └── chroma.sqlite3
    │   └── [文件名]/
    │       └── chroma.sqlite3
    └── uploaded/                   # 上传文档的向量数据库（重启会删除）
        ├── chroma/
        │   └── chroma.sqlite3
        └── [文件名]/
            └── chroma.sqlite3
```

## 技术实现

### 1. 文档处理
- 使用 PyPDFLoader 加载 PDF 文档
- 对文档进行分块处理，提高检索效率
- 为每个文档添加元数据，包括文件名和页码

### 2. 向量数据库
- 使用 Chroma 作为向量数据库
- 为每个 PDF 文件创建独立的向量数据库目录
- 支持从多个向量数据库中检索内容

### 3. 检索优化
- 使用真实的相似度分数进行排序
- 实现文档去重，避免重复内容
- 综合所有相关文档的信息，提供更全面的回答

### 4. 界面设计
- 使用 Gradio 构建交互式 Web 界面
- 支持多文件上传
- 提供温度调节滑块，控制回答的创造性
- 支持点赞/点踩反馈

## 注意事项

1. 上传的 PDF 文件会自动保存在 `data/docs2` 目录（Preprocessed doc 模式）
2. 向量数据库会以文件名命名保存在相应目录
3. 重启网站时，所有数据都会保留
4. 查询时会从所有可用的向量数据库中检索相关内容
5. 参考资料中显示的是文档的文件名，便于识别来源
   
## 实现效果
![alt text](images/upload.png)
![alt text](images/Processed_chat.png)
![alt text](images/Upload_doc_chat.png)

