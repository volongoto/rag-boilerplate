from smolagents import ToolCallingAgent, OpenAIServerModel, tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_agent_rag(query: str, api_base: str, api_key: str, model_name: str, vectordb) -> str:
    """
    使用 Smolagents 和 RAG Retriever 执行包含思考步骤的任务计算。
    """
    
    @tool   
    def retriever(search_query: str) -> str:
        """
        根据用户的查询，执行向量数据库的相似性搜索，并返回结果的字符串表示形式。

        Args:
            search_query: 要查询的字符串。此字符串将用于在向量数据库中进行相似性搜索。
        """
        logger.info(f"Retriever 正在查询: {search_query}")
        results = vectordb.similarity_search(search_query, k=5)
        
        combined_results = "\n\n".join([f"资料{i+1}: {result.page_content}" for i, result in enumerate(results)])
        return combined_results
    try:
        model = OpenAIServerModel(
            model_id=model_name,
            api_base=api_base,
            api_key=api_key,
        )
        
        rag_agent_prompt = f"""
根据你的知识库，回答以下问题。
请只回答问题，回答应该简洁且与问题相关。
如果你无法找到信息，不要放弃，尝试使用不同的参数再次调用你的 retriever 工具。
确保通过多次使用语义不同的查询来完全覆盖问题。
你的查询不应是问题，而是肯定形式的句子：例如，与其问"如何从 Hub 加载 bf16 模型？"，不如问"从 Hub 加载 bf16 权重"。

Question:
{query}"""

        agent = ToolCallingAgent(tools=[retriever], model=model, add_base_tools=False)
        
        logger.info("Agent 正在开始执行...")
        response = agent.run(rag_agent_prompt)
        
        return str(response)
    except Exception as e:
        logger.exception("Agent 模式执行出错")
        return f"查询或调用失败: {str(e)}"

# 保持作为单独脚本可运行
if __name__ == "__main__":
    _test_key = os.getenv("OPENROUTER_API_KEY", "test")
    # 这里为了独立测试单独加一个临时加载
    from langchain_huggingface import HuggingFaceEmbeddings
    tmp_db = FAISS.load_local("vector_db", embeddings=HuggingFaceEmbeddings(model_name="thenlper/gte-small"), allow_dangerous_deserialization=True)
    print(run_agent_rag("孙悟空有两个师傅,他们分别是谁?", "https://openrouter.ai/api/v1", _test_key, "google/gemini-2.0-flash-lite-preview-02-05:free", tmp_db))
