# 📚 企业级智能文档问答系统 (Enterprise RAG-Based QA System)

一个完全从零手搓的 RAG（检索增强生成）全栈应用。支持多格式文档实时上传、元数据管理、语义检索、Rerank 精排，并结合本地/云端大模型实现高精度的企业级私有知识库问答。

## 🌟 核心亮点

- **全链路自研与双库联动架构**：未依赖 LangChain 等重型框架。引入 **PostgreSQL** 管理业务元数据（文件信息、上传时间、状态），使用 **Qdrant** 专注向量检索，实现业务层与向量层的彻底解耦。
- **企业级数据防污染与去重**：内置 **MD5 文件指纹校验**机制，毫秒级拦截重复上传，从源头杜绝向量库污染；提供一键清空知识库（双库重置）功能，确保环境纯净。
- **多格式文档实时解析引擎**：摆脱硬编码测试数据，支持用户通过 Web 端上传 PDF 与 Word（.docx）文件，动态提取文本并自动清洗（包括解决复杂 PDF 字体加密问题）。
- **两阶段检索架构 (Two-Stage Retrieval)**：引入 `bge-reranker-base` 交叉编码器，构建“向量粗排召回 + Rerank 精排”架构，有效解决向量检索的语义漂移问题。
- **高可用防幻觉约束 (Few-Shot & JSON)**：摒弃简单的文本拼接，在 Prompt 中引入 **Few-Shot (少样本提示)** 加强防幻觉约束；强制大模型输出 **结构化 JSON**（区分 answer 与 sources），前端可精准溯源引用，达到商业级交互标准。

## 📊 性能评估与调优数据 (Performance & Eval)

我们在测试集上进行了严格的 A/B 测试对比，并进行了极端的“脏数据压力测试”：

| 评估指标 | Rerank 关闭 (纯向量检索) | Rerank 开启 (交叉编码器精排) |
| :--- | :--- | :--- |
| **回答准确率 (纯净数据)** | 100.00% | 100.00% |
| **回答准确率 (高仿噪音压测)** | 50.00% (被误导) | 50.00% (被字面连贯性欺骗) |
| **平均响应延迟** | 0.75 秒/次 | 1.07 秒/次 |

> **压测复盘**：测试证明 Rerank 并非万能，面对逻辑连贯的“专业伪知识”时也会失效。这促成了后续架构升级：通过**语义切块**将真伪数据物理隔离，并通过**正则白名单**在入库前拦截无专业词汇的噪音。优化后，系统成功在混合垃圾数据中保持了 100% 的准确率。

## 🛠️ 技术栈

- **前端交互**: Gradio (支持时区切换、文件列表展示)
- **后端服务**: FastAPI 架构, Python
- **向量数据库**: Qdrant (Docker 部署)
- **关系型数据库**: PostgreSQL + SQLAlchemy (Docker 部署)
- **Embedding 向量化**: BAAI/bge-small-zh-v1.5
- **Rerank 重排序**: BAAI/bge-reranker-base
- **本地推理**: Ollama (Qwen2.5-7B)
- **云端大模型**: DeepSeek API
- **文档解析**: PyMuPDF, pdfplumber, python-docx

## 🚀 快速启动

1. 确保 Qdrant 与 PostgreSQL 容器正在运行 (`docker start qdrant-db pg-db`)
2. 激活虚拟环境 (`source venv/bin/activate`)
3. 启动 Web UI (`python app.py`)
4. 访问 `http://127.0.0.1:7860`

---
*Created with ❤️ by wjl-518927. Focusing on high-performance and reliable AI Engineering.*