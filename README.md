# RAG Agent 多模型智能比较系统 (Web 对比版)

> **致谢与声明**
> 本项目是在开源项目 [astordu/rag_agent](https://github.com/astordu/rag_agent) 的基础之上进行了深度优化及现代化架构重构。感谢原作者为《西游记》智能数据切片及基本 Agent 调度的雏形贡献思路！

本项目将带您在一个纯净现代的**双屏大乱斗 Web 界面**中，直观比对两种截然不同的 AI 在面对相同的《西游记》深层次问答时的反应与智能程度：
1. **传统 RAG (Naive RAG)**：单纯地通过计算余弦相似度“搜”出几篇文本贴在问题最后交给 LLM 做阅读理解。
2. **构建流式 Agent (Agentic RAG)**：模型会自己手握一个基于向量提取的“工具 (tool)”，当它不知道答案时，它会不断转换角度反复调用工具搜刮信息，进行“多步深度思考”。

---

## ✨ 核心优化与新特性 

我们在原脚本基础上进行了大规模的重制，并带来了以下全新体验特性：

- 🚀 **一站式可视化 Web 界面**：直接废弃了原本黑压压、单线进程的运行脚本，重构了纯异步大并发的 `FastAPI` 后端服务并内置精美的 HTML/JS 对比终端。
- ⚙️ **跨平台模型动态适配**：无需频繁更改代码！网页顶部提供完全开放的自定义参数表，支持一秒切换使用 **OpenRouter**、**硅基流动（SiliconFlow）** 等市面上的任意模型格式接口与密钥，且自动缓存在本地。
- 🛡️ **解决多重抢占死锁**：重构并解耦了底层资源层，通过 Fastapi 生命周期预先完成 FAISS 库挂载并做注入共享，消灭了并发时出现的 HuggingFace 文件锁挂起 Bug，出字提速数倍！
- 🐳 **终极无脑 Docker 化部署**：不再需要配置复杂的 Python 环境，包含依赖文件打包、向量数据缓存和 HuggingFace 模型权重目录挂载均通过配置管理，享受一行命令光速一键启动！

---

## 🛠️ 快速启动 (Docker 一键直达)

### 1. 配置必要的环境
修改或者创建项目根底下的 `.env` 文件。虽然你在网页端也可以打字输 Key，但在跑容器前这里依然建议写好默认参数用于容器下载代理网络等（非强制）：
```env
# 硅基流动或 OpenRouter 对应的 BaseURL （如果使用）
OPENROUTER_API_KEY=你的_API_KEY
HF_ENDPOINT=https://hf-mirror.com
HF_HOME=/root/.cache/huggingface
```

### 2. 🚀 我只想快速体验回答对比！ (极简启动版)

如果你的源码里面**已经有了 `vector_db` 文件夹**（即早就提前将《西游记白话文》切片完毕产生向量库了），请不要去重造轮子！
直接在终端键入：
```bash
docker-compose up rag-web
```
> ***提示***：由于网络问题，如果在启动初始卡在下载 `gte-small` 的底层模型许久属于正常情况，请耐心等待几分钟将其下载进物理缓存卷。

等待提示 `Application startup complete` 之后，马上打开浏览器去享受多线程对比推理过程吧！
👉  **体验地址：[http://localhost:8000](http://localhost:8000)**

---

### 3. 🏗️ 我改了小说，想从零重构向量库！(完整流水线版)

如果你连知识库也想自己切割（或是第一次使用没有 `vector_db`），你可以启动带数据的重新切割装配流（耗时极久）：
```bash
# 这个命令包含了数据切片重建模块（rag-init）的执行。跑完了再用上面的命令去跑 web 面板
docker-compose up rag-init --build
```

---

## ⚙️ 核心技术栈简述
- **核心推理框架**：`smolagents`
- **向量数据库与切割**：`LangChain` + `FAISS`
- **句向量特征嵌入层**：HuggingFace `thenlper/gte-small`
- **Web 高并发流服务器**：`FastAPI` + `Uvicorn`
- **视图层**：极简原生 `HTML5` + `CSS3` + `Fetch API`
- **容器与微服务方案**：`Docker` & `docker-compose`
