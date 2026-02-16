import sys
import runpy
import torch
from vllm import ModelRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

# 1. 导入你的自定义模型
from custom_qwen_vllm import CustomQwen2_5_VL

# 注册模型架构
ModelRegistry.register_model("CustomQwen2_5_VL", CustomQwen2_5_VL)
print(f"✅ Model 'CustomQwen2_5_VL' registered.")

# ==============================================================================
# 2. 定义 Processor (处理实际数据)
# ==============================================================================
from typing import Dict, Any, List
class CustomQwen2VLProcessor:
    def __init__(self, ctx):
        self.ctx = ctx
        # 获取 Qwen2.5-VL 的默认配置
        self.hf_config = ctx.get_hf_config(CustomQwen2_5_VL)

    def apply(self, data: Any, **kwargs) -> Dict[str, torch.Tensor]:
        """
        这个函数在推理时被调用，负责将 inputs['multi_modal_data'] 转为模型 forward 需要的 tensor
        """
        # 1. 统一转为 list
        if not isinstance(data, list):
            data = [data]

        pixel_values = []
        pixel_values_maps = []
        image_grid_thw = []

        for item in data:
            # 确保转为 Tensor (BFloat16, CUDA)
            if not isinstance(item, torch.Tensor):
                # 假设传入的是 numpy array 或 list
                item = torch.tensor(item, device="cuda", dtype=torch.bfloat16)
            
            # 【分流逻辑】
            # 假设 Map Encoder 输入维度是 512 (根据你的代码 map_feats: [..., 512])
            if item.dim() >= 1 and item.shape[-1] == 512:
                # ---> 这是一个 Map
                # 确保是 [N, 512] 或者 [H, W, 512] 并 flatten
                if item.dim() == 3: # [H, W, D]
                    item = item.view(-1, item.shape[-1])
                pixel_values_maps.append(item)
            else:
                # ---> 这是一个 Image
                # Qwen2.5-VL 要求 image 是 flatten 的 patch 特征
                # 并且必须提供 image_grid_thw [t, h, w]
                pixel_values.append(item)
                
                # [Critical] 计算 grid_thw
                # 如果你传入的是原始像素，需要 transform。
                # 如果你传入的是已经处理好的 Feature，你需要根据 feature 数量反推 grid
                # 这里假设传入的是 Feature [N, D]，且 t=1
                # N = h * w
                n_tokens = item.shape[0]
                h = int(np.sqrt(n_tokens))
                w = h 
                # 如果不是正方形，这里会报错，实际使用建议在 Client 端处理好 grid 传过来
                grid = torch.tensor([1, h, w], device="cuda", dtype=torch.long)
                image_grid_thw.append(grid)

        result = {}
        if pixel_values:
            result["pixel_values"] = torch.cat(pixel_values, dim=0)
            result["image_grid_thw"] = torch.stack(image_grid_thw, dim=0)
        
        if pixel_values_maps:
            result["pixel_values_maps"] = torch.cat(pixel_values_maps, dim=0)

        return result

# ==============================================================================
# 3. 定义 Info 和 Dummy Inputs (vLLM v0.7 必须项)
# ==============================================================================

# 3.1 Processing Info (定义支持的模态信息)
class CustomProcessingInfo:
    def __init__(self, ctx):
        self.ctx = ctx
        
    def get_supported_modalities(self) -> List[str]:
        # 我们复用了 image 通道
        return ["image"]

    def get_hf_config_cls(self):
        return None # 使用默认

# 3.2 Dummy Inputs (用于 vLLM 启动时的显存 Profiling)
class CustomDummyInputsBuilder:
    def __init__(self, ctx):
        self.ctx = ctx
        
    def get_dummy_processor_inputs(self, seq_len: int, **kwargs):
        """
        生成假的输入数据，让 vLLM 跑一次 forward 来计算显存占用。
        必须包含 pixel_values_maps，否则 vLLM 不会给它分配显存。
        """
        # 模拟一个 Image (Qwen2.5-VL hidden_size=3584 usually)
        # 假设 256 个 tokens (16x16)
        dummy_image = torch.zeros(256, 3584, dtype=torch.bfloat16, device="cuda")
        
        # 模拟一个 Map (根据你的定义: 320x320 下采样后是 80x80 = 6400 tokens?)
        # 你的 map encoder 输出是 config.hidden_size，但输入是 in_dim=512
        # MapEncoder forward 输入: [320, 320, 512] -> flatten -> [102400, 512]
        dummy_map = torch.zeros(320 * 320, 512, dtype=torch.bfloat16, device="cuda")
        
        # 返回 list，因为我们的 processor 接收 list
        return {
            "image": [dummy_image, dummy_map]
        }

# ==============================================================================
# 4. 注册 (适配你提供的函数签名)
# ==============================================================================
print("🔧 Registering processor using v0.7+ API...")

# 定义工厂函数 (vLLM 需要 Factory，不是 Instance)
def processor_factory(ctx):
    return CustomQwen2VLProcessor(ctx)

def info_factory(ctx):
    return CustomProcessingInfo(ctx)

def dummy_inputs_factory(ctx):
    return CustomDummyInputsBuilder(ctx)

# 【核心调用】
# 根据你提供的源码，register_processor 返回一个 wrapper (装饰器)
# 所以我们需要手动调用这个 wrapper
# 1. 获取装饰器
decorator = MULTIMODAL_REGISTRY.register_processor(
    processor=processor_factory,
    info=info_factory,
    dummy_inputs=dummy_inputs_factory
)

# 2. 应用装饰器到你的模型类
# 这会修改 CustomQwen2_5_VL._processor_factory
CustomQwen2_5_VL = decorator(CustomQwen2_5_VL)

print("✅ Processor registered successfully!")


# if __name__ == "__main__":
#     # 只有主进程才执行这部分！
    
#     sys.argv = [
#         "vllm",
#         "--model", "/data/lhx/llama_factory_with_map_encoder/saves/qwen2_5vl-7b/full/sft_v1/checkpoint-10000",
#         "--trust-remote-code",
#         "--port", "8000",
#         "--gpu-memory-utilization", "0.95" # 建议加上显存限制防止OOM
#     ]

#     print("🚀 Starting vLLM API Server in Main Process...")
#     runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")

if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description="vLLM OpenAI-Compatible RESTful API server."
    )
    parser = make_arg_parser(parser)
    
    args = parser.parse_args()
    import asyncio
    asyncio.run(run_server(args))