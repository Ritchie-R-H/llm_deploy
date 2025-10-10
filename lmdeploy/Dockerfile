FROM nvcr.io/nvidia/pytorch:24.04-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_NO_SCIPY=1

# 安装 LMDeploy
RUN pip install -U pip && pip install lmdeploy

# 固定 transformers 版本到 LMDeploy 兼容范围（≤4.56.1）
RUN pip install --force-reinstall "transformers==4.56.1"

# 处理 NumPy 2.x 与 SciPy/Sklearn 的二进制兼容问题
RUN pip install --force-reinstall "numpy==1.26.4" "scipy==1.11.4" "scikit-learn==1.3.2"

WORKDIR /srv

# 复制启动脚本，并修正 Windows 的 CRLF（\r\n）为 LF（\n）
COPY start.sh /srv/start.sh
RUN sed -i 's/\r$//' /srv/start.sh && chmod +x /srv/start.sh

EXPOSE 8000

# 运行时可通过环境变量覆盖
ENV BASE_MODEL="/models/merged_model" \
    PORT=8000

CMD ["/srv/start.sh"]
