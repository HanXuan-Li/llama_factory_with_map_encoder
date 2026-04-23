

export PATH="/opt/conda/bin:$PATH"


export PYTHONPATH=/apdcephfs_wzj/share_304937439/huxley/codebase/llama_factory_with_map_encoder/src:$PYTHONPATH


使用以下命令确认当前 `llamafactory-cli` 对应的路径：
```bash
python -c "import llamafactory; print(llamafactory.__file__)"
```

配置网络代理
```bash
export http_proxy=http://star-proxy.oa.com:3128/
export https_proxy=http://star-proxy.oa.com:3128/
export no_proxy=localhost,127.0.0.1,28.33.*
```

pip install wandb

清理进程
pkill -f python


## 双塔训练手册
### 训练脚本
1. 将原始qwen模型转化为双塔模型
    ```bash
    python copy_visual_to_map_encoder.py \
        --src_model_path /apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-Instruct \
        --dst_model_path /apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-with-map-encoder
    ```

2. 训练
    ```bash
    bash STEP_train_sft.sh
    ```

3. 测试

    用于初步判断结果对不对
    ```bash
    bash test.sh
    ```

4. 导出模型
    ```bash
    bash export.sh
    ```

### 部署脚本
1. 迁移模型后，需要在新的机子上`将原始qwen模型转化为双塔模型`；然后将模型中`_name_or_path`改为`dst_model_path`路径。
    ```bash
    python copy_visual_to_map_encoder.py \
        --src_model_path /apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-Instruct \
        --dst_model_path /apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-with-map-encoder
    ```

2. 启动vllm
    - 确保环境
        - 在计算所的机子上，使用
        ```bash
        conda activate llama_factory_v1
        ```
        - 在公司机子上，使用
        ```bash
        pip install vllm==0.14.1 --upgrade
        ```

    - 修改模型config.json中的2个`architectures`为`CustomQwen2_5_VL`
    - 启动vllm
        ```bash
        cd vllm
        bash run_server.sh
        ```

3. infer

    切换到新的terminal，执行例子：
    ```bash
    python tets_vllm_v2.py
    ```