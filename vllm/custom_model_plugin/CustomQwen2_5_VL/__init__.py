from vllm import ModelRegistry
from .custom_qwen_vllm import CustomQwen2_5_VLForConditionalGeneration

def register():
    ModelRegistry.register_model("CustomQwen2_5_VL", CustomQwen2_5_VLForConditionalGeneration)