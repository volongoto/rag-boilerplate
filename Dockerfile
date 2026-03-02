FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 设置 Pip 国内镜像源以加速依赖安装
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 首先只复制 requirements.txt 以利用 Docker 缓存层
COPY requirements.txt .

# 安装依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目所有文件到容器中
COPY . .

# 默认设置运行命令，但可以通过 docker-compose.yml 覆盖
CMD ["python", "rag_agent.py"]
