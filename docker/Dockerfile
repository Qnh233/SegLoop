FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel

# 设置工作目录
WORKDIR /mmseg

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    git \
    wget \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# 安装 OpenMMLab 依赖
RUN pip install --no-cache-dir \
    openmim \
    mmengine>=0.9.0

# 安装 mmsegmentation
RUN pip install --no-cache-dir \
    "mmcv>=2.0.0" \
    && mim install "mmsegmentation>=1.0.0"

# 验证安装
RUN python -c "import mmseg; import torch; print(f'mmseg={mmseg.__version__}, torch={torch.__version__}, cuda={torch.cuda.is_available()}')"

# 创建工作目录
RUN mkdir -p /experiments

# 设置环境变量
ENV PYTHONPATH=/mmseg:$PYTHONPATH
ENV CUDA_VISIBLE_DEVICES=0

# 默认命令（训练调用时会被覆盖）
CMD ["python", "--version"]
