#!/bin/bash

# --- 配置部分 ---
# 设置镜像站地址
# export HF_ENDPOINT="https://huggingface.co"
# export HF_ENDPOINT="https://hf-mirror.com"
# echo "HF_ENDPOINT: $HF_ENDPOINT"

# 模型 ID
# REPO_ID="MussEsSein/STEP-sft-Qwen2.5-VL-7B-Instruct"
REPO_ID="MussEsSein/STEP-sft-Qwen3-VL-8B-Instruct"

# 指定 Revision (checkpoint)
# REVISION="full_bs256_token81_ckp1200"
# REVISION="lora_STEP_sft_one_vision_bs256_crop_560_clean_0221"
# REVISION="full_STEP_sft_one_vision_bs256_crop_560_clean_0221"
# REVISION="full_STEP_sft_one_vision_bs128_crop_560_clean_v3_Ahead"
REVISION="qwen3vl_8b_full_STEP_sft_one_vision_bs128_crop_560_clean_v3_Ahead"



# 本地保存路径
# LOCAL_DIR="./models/Qwen2.5-sft/STEP-sft-Qwen2.5-vl-7b-full-bs256-token81-ckp1200"
# LOCAL_DIR="./models/Qwen2.5-sft/STEP-sft-Qwen2.5-vl-7b-full-bs128-token81-ckp2700"
# LOCAL_DIR="/data/lhx/llama_factory_with_map_encoder/models/Qwen2.5-sft/STEP-full-one-vision-bs128-crop-560-clean-v3-Ahead"
LOCAL_DIR="/data/lhx/llama_factory_with_map_encoder/models/Qwen3-sft/qwen3-STEP-full-one-vision-bs128-crop-560-clean-v3-Ahead"



echo "-----------------------------------"
echo "正在下载模型..."
echo "地址: $HF_ENDPOINT"
echo "模型 ID:  $REPO_ID"
echo "Revision: $REVISION"
echo "保存路径: $LOCAL_DIR"
echo "-----------------------------------"

# 检查是否安装了 huggingface-hub
# if ! command -v huggingface-cli &> /dev/null
# then
#     echo "未检测到 huggingface-cli，正在为你安装..."
#     pip install -U huggingface_hub
# fi

# 执行下载
# --resume-download: 支持断点续传
# --local-dir-use-symlinks: 设为 False，直接存储物理文件而非软链接
hf download \
    $REPO_ID \
    --revision $REVISION \
    --local-dir $LOCAL_DIR 


echo "-----------------------------------"
echo "✅ 下载完成！"