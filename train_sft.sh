# CUDA_VISIBLE_DEVICES=0,5 FORCE_TORCHRUN=1 llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_v1.yaml
# CUDA_VISIBLE_DEVICES=2,6 FORCE_TORCHRUN=1 llamafactory-cli eval --model_name_or_path saves/qwen2_5vl-7b/full/sft_v1/checkpoint-50000 --template qwen2_vl --dataset map_inst_answer_v1
# CUDA_VISIBLE_DEVICES=2,6 python scripts/vllm_infer.py --model_name_or_path saves/qwen2_5vl-7b/full/sft_v1/checkpoint-50000 --template qwen2_vl --dataset map_inst_answer_v1
# CUDA_VISIBLE_DEVICES=2,6 FORCE_TORCHRUN=1 llamafactory-cli eval examples/train_full/qwen2_5vl_full_sft_v1_test.yaml


CUDA_VISIBLE_DEVICES=0,1 FORCE_TORCHRUN=1 llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_test_two_vision_tower.yaml

