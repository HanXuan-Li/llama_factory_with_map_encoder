# python fix_model.py
CUDA_VISIBLE_DEVICES=4,5,6,7 llamafactory-cli train examples/inference/qwen2_5vl_map_encoder.yaml
CUDA_VISIBLE_DEVICES=4,5,6,7 llamafactory-cli train examples/inference/qwen2_5vl_map_encoder_50000.yaml