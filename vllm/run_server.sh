# conda activate llama_factory_v1

cd custom_model_plugin
pip install -e .
cd ../

CUDA_VISIBLE_DEVICES=0 vllm serve /data/lhx/llama_factory_with_map_encoder/saves/qwen2_5vl-7b/full/sft_v1/checkpoint-10000 --served-model-name qwen2_sft_v1 --port 8081