#!/bin/bash

# conda activate
source ~/anaconda3/etc/profile.d/conda.sh
conda activate my_llama_factory
echo "Environment activated!"

# export all_proxy="http://127.0.0.1:7892"
export all_proxy="http://10.156.216.30:16371"
# export all_proxy="http://10.128.216.81:10808"

# 连接Google测试，如果失败返回失败
if curl --output /dev/null --silent --head --fail "https://www.google.com"; then
    echo "Connected to Google!"
else
    echo "Failed to connect to Google!"
fi