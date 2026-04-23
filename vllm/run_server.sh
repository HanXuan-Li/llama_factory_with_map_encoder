# conda activate llama_factory_v1
# pip install vllm==0.14.1 --upgrade
# 修改模型config.json中的architectures为CustomQwen2_5_VL

cd custom_model_plugin
pip install -e .
cd ../

# CUDA_VISIBLE_DEVICES=0 vllm serve /apdcephfs_wzj/share_304937439/huxley/codebase/llama_factory_with_map_encoder/output/STEP_sft_qwen2_5vl_bs128_crop_560_Ahead_two_tower_0303_2 --served-model-name qwen2_sft_v1 --port 8081
vllm serve /apdcephfs_wzj/share_304937439/huxley/codebase/llama_factory_with_map_encoder/saves/STEP/qwen2_5vl-7b/full/STEP_sft_qwen2_5vl_bs128_crop_560_Ahead_two_tower_0303_2 --served-model-name qwen2_sft_v1 --port 8081