from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import os
import asyncio

# 引入抽离后的 RAG 执行函数
from rag_naive import run_naive_rag
from rag_agent import run_agent_rag

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局向量数据库存放区
global_vectordb = None

app = FastAPI(title="RAG Agent Comparer System")

@app.on_event("startup")
async def startup_event():
    global global_vectordb
    logger.info("Server Startup: 准备全局预加载向量数据库及 Embedding 模型...")
    try:
        embedding_model = HuggingFaceEmbeddings(model_name="thenlper/gte-small")
        # 如果模型需要现下载，这里会只进行一次安全的单线程下载行为，不会引发竞争
        global_vectordb = FAISS.load_local("vector_db", embeddings=embedding_model, allow_dangerous_deserialization=True)
        logger.info("Server Startup: 向量知识库挂载就绪！可以开放请求。")
    except Exception as e:
        logger.error(f"全局挂载数据库失败: {e}")

# 定义前端请求的参数体模型
class ChatRequest(BaseModel):
    query: str
    api_base: str
    api_key: str
    model_name: str = "google/gemini-2.0-flash-lite-preview-02-05:free"  # 默认模型

# 提供一个简单的并行任务包装器
async def fetch_result(func, query, api_base, api_key, model_name, vectordb):
    try:
        # 由于原版内部使用了同步请求或 smolagents 的同步代码，我们需要将其转为异步执行以免阻塞主线程
        return await asyncio.to_thread(func, query, api_base, api_key, model_name, vectordb)
    except Exception as e:
        return f"执行出错: {str(e)}"

@app.post("/api/chat")
async def chat_compare(req: ChatRequest):
    if not req.query or not req.api_base or not req.api_key:
        raise HTTPException(status_code=400, detail="必须提供 query, api_base 和 api_key")
        
    print(f"收到请求，问题：{req.query} | Endpoint: {req.api_base}")

    if global_vectordb is None:
        raise HTTPException(status_code=500, detail="向量数据库尚未加载完成，请稍后再试")

    # 并发执行两个 RAG 链路以节约响应时间
    naive_task = fetch_result(run_naive_rag, req.query, req.api_base, req.api_key, req.model_name, global_vectordb)
    agent_task = fetch_result(run_agent_rag, req.query, req.api_base, req.api_key, req.model_name, global_vectordb)
    
    naive_answer, agent_answer = await asyncio.gather(naive_task, agent_task)
    
    return {
        "naive_response": naive_answer,
        "agent_response": agent_answer
    }

# 挂载前端静态文件目录 (把 ./static 映射为域名的 /static)
try:
    os.makedirs("static", exist_ok=True)
except Exception:
    pass

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    # 访问主域名默认重定向进前端页
    return RedirectResponse(url="/static/index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
