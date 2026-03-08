# RAG-GPT 系统架构图

## 一、整体架构

![alt text](images/system_architecture.png)


## 二、核心数据流

![alt text](images/dataflow.png)

## 三、模块依赖关系

![alt text](images/dependence.png)

## 四、文件目录结构

```
RAG-GPT/
│
├── configs/
│   └── app_config.yml              # 应用配置文件
│
├── data/
│   ├── docs/                       # 预处理文档目录
│   ├── docs_2/                     # 上传文档保存目录
│   ├── vectordb/
│   │   ├── processed/              # 预处理文档的向量数据库
│   │   └── uploaded/               # 上传文档的向量数据库
│   └── time_logs/                  # 时间日志记录
│
├── src/
│   ├── raggpt_app.py               # Gradio 主应用
│   ├── serve.py                    # PDF 文件服务器
│   ├── terminal_q_and_a.py         # 终端问答工具
│   ├── upload_data_manually.py     # 手动上传文档工具
│   └── utils/
│       ├── chatbot.py              # 聊天机器人核心
│       ├── query_rewrite.py        # 查询重写模块
│       ├── hybrid_search.py        # 混合检索模块
│       ├── rerank.py               # 重排序模块
│       ├── prepare_vectordb.py     # 向量数据库准备
│       ├── upload_file.py          # 文件上传处理
│       ├── summarizer.py           # 文档摘要器
│       ├── load_config.py          # 配置加载器
│       ├── ui_settings.py          # UI 设置
│       └── utilities.py            # 通用工具
│
├── models--BAAI--bge-reranker-base/    # Reranker 模型
├── models--BAAI--bge-small-zh-v1.5/    # Embedding 模型
│
├── api.env                         # API 密钥 (环境变量)
├── requirements.txt                # Python 依赖
├── README.md                       # 项目说明
│
└── [下载脚本]
    ├── bge_download.py             # 下载 BGE 模型
    ├── download_reranker_base.py   # 下载轻量级 Reranker
    └── download_model_simple.py    # 简化下载脚本
```

## 五、关键技术栈

| 层级 | 技术/工具 | 用途 |
|------|----------|------|
| **前端** | Gradio | Web 交互界面 |
| **后端** | Python 3.13 | 核心业务逻辑 |
| **LLM** | 火山引擎 Ark API | DeepSeek 对话模型 |
| **向量数据库** | ChromaDB | 文档向量存储与检索 |
| **Embedding** | BAAI/bge-small-zh-v1.5 | 文本向量化 |
| **Reranker** | BAAI/bge-reranker-base | 检索结果重排序 |
| **文档处理** | PyPDF2 / pdfplumber | PDF 解析 |
| **配置管理** | PyYAML / python-dotenv | 配置文件处理 |
| **项目结构** | pyprojroot | 项目根目录管理 |

## 六、性能优化点

```
┌─────────────────────────────────────────────────────────────┐
│                      性能优化策略                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. 模型加载优化                                             │
│     ├── 全局缓存 BGE Reranker 模型 (避免重复加载)            │
│     ├── 使用轻量级模型 (500MB vs 2.24GB)                     │
│     └── 本地模型优先 (避免网络下载)                          │
│                                                             │
│  2. 检索优化                                                 │
│     ├── 限制 Rerank 文档数量 (最多10个)                      │
│     ├── 批处理计算 (batch_size=8)                            │
│     └── 混合检索 (向量+关键词)                               │
│                                                             │
│  3. 流式输出优化                                             │
│     ├── LLM 流式响应 (减少等待时间)                          │
│     ├── 实时 yield 更新 (逐字显示)                           │
│     └── 首token时间记录 (监控性能)                           │
│                                                             │
│  4. 时间监控                                                 │
│     ├── Query Rewrite 耗时                                   │
│     ├── 向量检索耗时                                         │
│     ├── Rerank 耗时                                          │
│     ├── LLM 首token时间                                      │
│     ├── LLM 总耗时                                           │
│     └── 端到端总耗时                                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 七、部署架构

```
┌─────────────────────────────────────────────────────────────┐
│                         用户浏览器                            │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ HTTP
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Gradio 应用 (端口 7860)                   │
│                    python src/raggpt_app.py                  │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ 本地调用
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   PDF 文件服务器 (端口 8000)                  │
│                    python src/serve.py                       │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ 文件读取
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      本地文件系统                             │
│         data/docs/, data/vectordb/, models--BAAI--*/         │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ API 调用
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   火山引擎 Ark API (云端)                     │
│              https://ark.cn-beijing.volces.com               │
└─────────────────────────────────────────────────────────────┘
```

---

**版本**: RAG-GPT v2.0  
**更新日期**: 2026-03-09  
**作者**: RAG-GPT Team
