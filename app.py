import gradio as gr
import os
import uuid
import time
import fitz  # PyMuPDF
import pdfplumber
from docx import Document
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
from database import SessionLocal, DocumentRecord  # 导入刚才写的数据库配置
import hashlib 
from datetime import timedelta
import json

load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# ================= 初始化 =================
print("⏳ 正在加载模型与数据库...")
embedding_model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
qdrant_client = QdrantClient(host="localhost", port=6333)
llm_client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

COLLECTION_NAME = "user_documents"

# 确保向量集合存在
if not qdrant_client.collection_exists(collection_name=COLLECTION_NAME):
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=512, distance=Distance.COSINE),
    )

# ================= 核心逻辑：解析与入库 =================
def process_file(file):
    if file is None:
        return "⚠️ 请先上传一个文件。"
    
    file_path = file.name
    filename = os.path.basename(file_path)
    ext = os.path.splitext(filename)[1].lower()
    
      # ================= 新增：文件指纹去重 =================
    # 计算文件的 MD5 哈希值
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    file_hash = hasher.hexdigest()
    
    db = SessionLocal()
    try:
        # 查库，看看这个哈希值是不是已经存在了
        existing_doc = db.query(DocumentRecord).filter(DocumentRecord.file_hash == file_hash).first()
        if existing_doc:
            return f"⚠️ 文件《{filename}》已经上传过了，请勿重复添加！"
    except Exception as e:
        print(f"查重失败: {e}")
    finally:
        db.close()
    # ======================================================
    # 1. 解析文件
    full_text = ""
    try:
        if ext == ".pdf":
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n"
        elif ext == ".docx":
            doc = Document(file_path)
            for para in doc.paragraphs:
                if para.text.strip():
                    full_text += para.text + "\n"
        else:
            return f"❌ 暂不支持 {ext} 格式，请上传 PDF 或 DOCX。"
    except Exception as e:
        return f"❌ 文件解析失败: {str(e)}"
        
    if not full_text.strip():
        return "⚠️ 解析出的内容为空，可能是扫描版或图片文件。"

    # 2. 切块 (保留自然段换行)
    paragraphs = full_text.split('\n')
    chunks = []
    current_chunk = ""
    for p in paragraphs:
        p = p.strip()
        if not p: continue
        if len(current_chunk) + len(p) < 400:
            current_chunk += p + "\n"
        else:
            if len(current_chunk) > 50: chunks.append(current_chunk.strip())
            current_chunk = p + "\n"
    if len(current_chunk) > 50: chunks.append(current_chunk.strip())

    # 3. 向量化并存入 Qdrant
    points = []
    for chunk in chunks:
        vector = embedding_model.encode(chunk).tolist()
        points.append(PointStruct(
            id=str(uuid.uuid4()), 
            vector=vector, 
            payload={"text": chunk, "source": filename}
        ))
    
    # 👈 注意：这里变成了纯粹的追加写入（upsert），不再清空旧集合
    qdrant_client.upsert(collection_name=COLLECTION_NAME, wait=True, points=points)
    
    # 4. 写入 PostgreSQL 数据库
    db = SessionLocal()
    try:
        new_record = DocumentRecord(
            filename=filename, 
            file_type=ext, 
            file_hash=file_hash,  # 👈 存入文件指纹
            status="成功入库"
        )
        db.add(new_record)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"数据库记录失败: {e}")
    finally:
        db.close()
        
    return f"✅ 解析成功！文件《{filename}》追加了 {len(chunks)} 个片段入库。您现在可以继续上传，或直接提问。"

# ================= 核心逻辑：清空数据库 =================
def clear_database():
    try:
        # 1. 清空 Qdrant 向量库
        if qdrant_client.collection_exists(collection_name=COLLECTION_NAME):
            qdrant_client.delete_collection(collection_name=COLLECTION_NAME)
            print(f"🧹 向量库 {COLLECTION_NAME} 已彻底清空。")
        
        # 重建空集合，防止后续上传报错
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=512, distance=Distance.COSINE),
        )

        # 2. 清空 PostgreSQL 中的文件记录
        db = SessionLocal()
        try:
            db.query(DocumentRecord).delete() # 删除表里所有记录
            db.commit()
            print("🧹 PostgreSQL 中的文件历史记录已清空。")
        except Exception as e:
            db.rollback()
            print(f"清空业务数据库失败: {e}")
        finally:
            db.close()

        return "✅ 所有历史数据（向量库 + 业务数据库）已成功清空，系统已重置！"
    except Exception as e:
        return f"❌ 清空失败: {str(e)}"

# ================= 核心逻辑：查询文件列表 =================
def list_documents(timezone_offset_str):
    db = SessionLocal()
    try:
        records = db.query(DocumentRecord).all()
        if not records:
            return "📭 当前知识库为空，还没有上传任何文件。"
        
        # 直接把传进来的字符串转成整数，比如把 "+8" 变成 8
        offset_hours = int(timezone_offset_str) 
        
        result = f"📊 **当前数据库中的文件列表（基于 {timezone_offset_str}）：**\n\n"
        for r in records:
            # 动态加上时区偏移量
            local_time = r.upload_time + timedelta(hours=offset_hours)
            time_str = local_time.strftime("%Y-%m-%d %H:%M:%S")
            
            result += f"- 📄 **{r.filename}** (类型: {r.file_type.upper()}, 上传时间: {time_str}, 状态: {r.status})\n"
        result += f"\n共计 **{len(records)}** 份文件。"
        return result
    except Exception as e:
        return f"❌ 查询失败: {str(e)}"
    finally:
        db.close()

# ================= 对话逻辑 =================
def chat_with_doc(question, history):
    if not question:
        return "", history
    
    try:
        # 1. 检索
        query_vector = embedding_model.encode(question).tolist()
        search_result = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=4
        )
        
        if not search_result.points:
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": "知识库为空，请先上传文档。"})
            return "", history
            
        contexts = [hit.payload['text'] for hit in search_result.points]
        context_text = "\n\n---\n\n".join(contexts)
        
        # 2. 拼装 Prompt (加入 Few-Shot 与 JSON 约束)
        prompt = f"""
        【系统指令】
        你是一个严谨的文档问答机器。你唯一的任务是从下方的【背景知识】中提取信息来回答用户。
        绝对禁止使用你预训练记忆中的任何知识！
        如果【背景知识】中找不到答案，请直接回复“未找到相关答案”。

        【参考示例】
        用户问题：今天天气怎么样？
        AI 回答：{{"answer": "未找到相关答案", "sources": "无"}}

        【背景知识】：
        {context_text}

        【用户问题】：
        {question}

        【输出要求】
        请严格以 JSON 格式输出，不要包含任何 Markdown 标记（如 ```json ），格式如下：
        {{
            "answer": "你的回答内容，如果找不到请填'未找到相关答案'",
            "sources": "该回答依据的文件名列表（从背景知识中提取），用逗号分隔"
        }}
        """
        
        # 3. 调用大模型
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个严谨的文档问答助手。只输出纯 JSON，不要输出 Markdown 格式。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        raw_answer = response.choices[0].message.content.strip()
        
        # 4. 解析 JSON (加入强容错)
        import json
        # 清理掉可能被大模型自作主张加上的 ```json 和 ``` 标记
        raw_answer = raw_answer.replace("```json", "").replace("```", "").strip()
        
        try:
            result_json = json.loads(raw_answer)
            answer_text = str(result_json.get("answer", "解析出错"))
            sources_text = str(result_json.get("sources", "未知"))
        except json.JSONDecodeError:
            # 保底：如果大模型抽风没输出合法 JSON，就原样展示
            answer_text = raw_answer
            sources_text = "未知"

        final_answer = f"{answer_text}\n\n*(引用来源: {sources_text})*"
        
    except Exception as e:
        # 捕获所有后端错误，防止前端崩溃
        final_answer = f"❌ 系统内部错误: {str(e)}"
        
    # 5. 将结果追加到对话历史 (强制转换类型防错)
    history.append({"role": "user", "content": str(question)})
    history.append({"role": "assistant", "content": str(final_answer)})
    return "", history

# ================= 前端界面 =================
with gr.Blocks(title="企业级文档智能问答系统") as demo:
    gr.Markdown("# 📂 企业级多格式文档问答系统")
    gr.Markdown("支持 PDF 与 Word 上传，自动解析入库。向量与元数据双库分离存储。")
    
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="上传 PDF / Word 文档", file_types=[".pdf", ".docx"])
            upload_btn = gr.Button("开始解析并入库", variant="primary")
             # 👇 新增：时区选择下拉框
            timezone_dropdown = gr.Dropdown(
                choices=["+8", "-5", "0", "+9"], # 只留纯数字
                value="+8",
                label="选择时区偏移量 (例如北京时间是+8)"
            )
            # 👇 新增：清空数据库按钮
            list_btn = gr.Button("📋 查看当前知识库文件", variant="secondary")
            clear_db_btn = gr.Button("🗑️ 清空当前知识库", variant="stop")
            
            status_text = gr.Textbox(label="操作状态", interactive=False, lines=4)
            
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="对话记录", height=500)
            with gr.Row():
                msg = gr.Textbox(label="输入你的问题", placeholder="例如：这份文档讲了什么？", scale=4)
                clear_chat_btn = gr.Button("清空对话屏幕")
                
    # 绑定事件
    upload_btn.click(process_file, inputs=file_input, outputs=status_text)
    
    # 👇 新增：绑定清空数据库事件
     # 👇 把下拉框的选项作为输入，传给 list_documents 函数
    list_btn.click(
        list_documents, 
        inputs=timezone_dropdown,  # 输入是下拉框的值
        outputs=status_text
    )
    clear_db_btn.click(clear_database, inputs=None, outputs=status_text)
    msg.submit(chat_with_doc, inputs=[msg, chatbot], outputs=[msg, chatbot])
    clear_chat_btn.click(lambda: None, None, chatbot, queue=False) # 注意这里改了个名字避免冲突

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)