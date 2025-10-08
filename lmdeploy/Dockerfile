FROM nvcr.io/nvidia/pytorch:24.04-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_NO_SCIPY=1

# 先装 LMDeploy
RUN pip install -U pip && pip install lmdeploy

# 🔧 兼容 transformers/peft（LMDeploy 需要 ≤4.56.1；LoRA 配置需要新 peft）
RUN pip install --force-reinstall "transformers==4.56.1" "peft==0.12.0" "accelerate>=0.33.0"

# 🔧 解决 NumPy 2.x 与 SciPy/scikit-learn 的二进制不兼容问题（统一到 NumPy 1.26）
RUN pip install --force-reinstall "numpy==1.26.4" "scipy==1.11.4" "scikit-learn==1.3.2"

WORKDIR /srv
COPY start.sh /srv/start.sh
RUN chmod +x /srv/start.sh

EXPOSE 8000
ENV BASE_MODEL="Qwen/Qwen2.5-1.5B-Instruct" \
    PORT=8000

CMD ["/srv/start.sh"]
