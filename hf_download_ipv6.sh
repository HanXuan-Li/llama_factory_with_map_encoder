#!/bin/bash

# 1. 关键：不要设置 HF_ENDPOINT，或者将其设为官方地址
export HF_ENDPOINT="https://huggingface.co"

# 2. 开启极速下载插件 (强烈建议)
export HF_HUB_ENABLE_HF_TRANSFER=1

REPO_ID="MussEsSein/STEP-sft-Qwen2.5-vl-7b"
REVISION="full_bs256_token81_ckp1200"
LOCAL_DIR="./models/Qwen2.5-sft/STEP-sft-Qwen2.5-vl-7b-full-bs256-token81-ckp1200"

echo "-----------------------------------"
echo "🌐 正在通过官方站 IPv6 通道下载..."
echo "-----------------------------------"

# 检查 hf_transfer 是否安装
if ! python3 -c "import hf_transfer" &> /dev/null; then
    echo "提示: 安装 hf_transfer 可以显著提高 IPv6 下的下载速度"
    pip install hf_transfer
fi

python3 - <<EOF
import socket
import os
import sys

# 强制 IPv6 补丁
old_getaddrinfo = socket.getaddrinfo
def forced_ipv6_getaddrinfo(*args, **kwargs):
    # 强制只返回 IPv6 (AF_INET6)
    return old_getaddrinfo(args[0], args[1], socket.AF_INET6, *args[3:], **kwargs)
socket.getaddrinfo = forced_ipv6_getaddrinfo

try:
    from huggingface_hub import snapshot_download
    
    print(f"🚀 正在连接官方节点 {os.getenv('HF_ENDPOINT')} ...")
    
    path = snapshot_download(
        repo_id="$REPO_ID",
        revision="$REVISION",
        local_dir="$LOCAL_DIR",
        local_files_only=False,
        token=True  # 如果遇到 401 错误，请先执行 huggingface-cli login
    )
    print(f"\n✅ 下载完成！模型路径: {path}")

except Exception as e:
    print(f"\n❌ 错误: {e}")
    print("\n排查建议:")
    print("1. 运行 'ping6 huggingface.co' 检查网络连通性")
    print("2. 如果是私有模型，请运行 'huggingface-cli login' 设置 Token")
    sys.exit(1)
EOF