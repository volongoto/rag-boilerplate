from smolagents import OpenAIServerModel
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_naive_rag(query: str, api_base: str, api_key: str, model_name: str, vectordb) -> str:
    """
    执行传统 RAG 搜索并请求 LLM 获取答案。
    """
    try:
        
        logger.info(f"正在查询: {query}")
        results = vectordb.similarity_search(query, k=5)
        logger.info("查询完成")
        
        combined_results = "\n\n".join([f"资料{i+1}: {result.page_content}" for i, result in enumerate(results)])
        
        naive_agent_prompt = f"""
根据以下提供的资料回答问题。
只能根据提供的资料回答。
如果无法从资料中找到答案，请回答"我不知道"或"资料中没有提供相关信息"。

参考资料：
{combined_results}

Question:
{query}
"""
        
        model = OpenAIServerModel(
            model_id=model_name,
            api_base=api_base,
            api_key=api_key
        )
        
        logger.info("正在发送至 Naive LLM...")
        # 记录发送完成获得的第一条文本消息内容
        response = model(messages=[{"role": "user", "content": naive_agent_prompt}])
        # 此处兼容 Smolagents 的返回类型 (通常是 string 或 Message)
        answer = response.content if hasattr(response, 'content') else str(response)
        
        return answer
    except Exception as e:
        logger.exception("Naive 模式执行出错")
        return f"查询或调用失败: {str(e)}"

# 保持作为单独脚本可运行
if __name__ == "__main__":
    _test_key = os.getenv("OPENROUTER_API_KEY", "test")
    from langchain_huggingface import HuggingFaceEmbeddings
    tmp_db = FAISS.load_local("vector_db", embeddings=HuggingFaceEmbeddings(model_name="thenlper/gte-small"), allow_dangerous_deserialization=True)
    print(run_naive_rag("孙悟空有两个师傅,他们分别是谁?", "https://openrouter.ai/api/v1", _test_key, "google/gemini-2.0-flash-lite-preview-02-05:free", tmp_db))
