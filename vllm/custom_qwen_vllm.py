import torch
import torch.nn as nn
import numpy as np
from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from vllm.model_executor.layers.linear import RowParallelLinear, ColumnParallelLinear
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

# ================= 1. 你的 MapEncoder (保持不变，但需确保 PyTorch 兼容性) =================
def get_2d_sincos_pos_embed(embed_dim, grid_h, grid_w, cls_token=False):
    # 建立网格坐标
    grid_h_coords = np.arange(grid_h, dtype=np.float32)
    grid_w_coords = np.arange(grid_w, dtype=np.float32)
    grid = np.meshgrid(grid_w_coords, grid_h_coords)
    grid = np.stack(grid, axis=0)  # 形状: (2, grid_h, grid_w)

    # 【关键修改】：不再 reshape 成 [2, 1, H, W]，保持 [2, H, W]
    # 或者如果你坚持要用 4 维，einsum 也要相应修改
    grid = grid.reshape([2, grid_h, grid_w]) 
    
    # 维度平分
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid)
    
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    
    pos_embed = pos_embed.reshape(1, grid_h, grid_w, embed_dim)
    return pos_embed

def get_1d_sincos_pos_embed_from_grid(dim, grid):
    assert dim % 2 == 0
    omega = np.arange(dim // 2, dtype=np.float32)
    omega /= dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    out = np.einsum('mhw,d->mhwd', grid, omega)  # (2, H, W, D/2)
    emb_sin = np.sin(out) # (2, H, W, D/2)
    emb_cos = np.cos(out) # (2, H, W, D/2)

    # 拼接 sin 和 cos，再拼接 H 和 W 的贡献
    emb = np.concatenate([emb_sin, emb_cos], axis=-1)  # (2, H, W, D)
    emb = np.concatenate([emb[0], emb[1]], axis=-1)    # (H, W, 2D)
    return emb

# ================= 2. 修改后的 MapEncoder 类 =================

class MapEncoder(nn.Module):
    def __init__(self, map_height: int, map_width: int, in_dim: int, out_dim: int, token_num: int):
        super().__init__()
        self.map_height = map_height
        self.map_width = map_width
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.token_num = token_num

        # -----------------------------------------------------------
        # [优化 1] 加入空间下采样：320 -> 80
        # 这一步能极大减少 Cross-Attention 的 KV 缓存空间
        self.pool_factor = 4
        self.target_h = map_height // self.pool_factor
        self.target_w = map_width // self.pool_factor
        self.pool = nn.AvgPool2d(kernel_size=self.pool_factor, stride=self.pool_factor)
        # -----------------------------------------------------------

        # 1. 输入投影
        self.proj = nn.Linear(in_dim, out_dim)
        
        # 2. 空间位置编码 (必须匹配池化后的 80x80)
        pos_embed = get_2d_sincos_pos_embed(out_dim, self.target_h, self.target_w)
        self.register_buffer("pos_embed", torch.from_numpy(pos_embed).float())

        # 3. 可学习的查询向量 (Query)
        self.latents = nn.Parameter(torch.zeros(1, token_num, out_dim))
        nn.init.trunc_normal_(self.latents, std=0.02)

        # 4. MultiheadAttention 拆分
        self.num_heads = 8
        self.head_dim = out_dim // self.num_heads
        self.q_proj = nn.Linear(out_dim, out_dim)
        self.k_proj = nn.Linear(out_dim, out_dim)
        self.v_proj = nn.Linear(out_dim, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        
        # 5. 后处理层
        self.ln_kv = nn.LayerNorm(out_dim)
        self.ln_q = nn.LayerNorm(out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim * 4),
            nn.GELU(),
            nn.Linear(out_dim * 4, out_dim)
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, map_feats: torch.Tensor) -> torch.Tensor:
        # map_feats: [B, 320, 320, 512]
        bsz, H, W, C = map_feats.shape
        
        # [执行下采样]
        x = map_feats.permute(0, 3, 1, 2)  # [B, 512, 320, 320]
        x = self.pool(x)                  # [B, 512, 80, 80]
        x = x.permute(0, 2, 3, 1)         # [B, 80, 80, 512]

        # 1. 投影与位置编码
        x = self.proj(x)                  # [B, 80, 80, out_dim]
        x = x + self.pos_embed.to(x.device, dtype=x.dtype)
        
        # 2. 准备 KV
        kv = x.reshape(bsz, -1, self.out_dim)
        kv = self.ln_kv(kv)
        
        # 3. 准备 Query
        q = self.latents.expand(bsz, -1, -1)
        q = self.ln_q(q)
        
        # 4. 注意力计算
        query = self.q_proj(q).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(kv).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(kv).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 确保使用 Flash Attention
        attn_out = F.scaled_dot_product_attention(query, key, value)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, -1, self.out_dim)
        attn_out = self.out_proj(attn_out)
        
        # 5. MLP
        out = q + attn_out
        out = out + self.mlp(self.norm(out))
        
        return out


# ================= 2. 继承并修改 vLLM 的 Qwen2.5-VL =================

class CustomQwen2_5_VL(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, config: ModelConfig, cache_config=None, quant_config=None):
        # 初始化父类
        super().__init__(config, cache_config, quant_config)
        
        # 初始化你的 MapEncoder
        # 注意：这里参数需要写死或者从 config 中读取（如果你把配置存进了 config.json）
        self.map_encoder = MapEncoder(
            map_height=320,
            map_width=320,
            in_dim=512,
            out_dim=config.hidden_size,
            token_num=324
        )
        
        # 定义特殊 Token ID (需与你训练时一致)
        self.featmap_pad_token_id = 151667

    def load_weights(self, weights):
        print("!!!!!!!!!")
        """
        【核心修改】：拦截 map_encoder 的权重，将干净的迭代器传给父类。
        """
        # 创建一个过滤器生成器
        def filter_weights(weights_iter):
            for name, loaded_weight in weights_iter:
                if "map_encoder" in name:
                    # 1. 找到对应的参数名
                    # LlamaFactory 出来的权重通常是 language_model.map_encoder...
                    # 或者是 model.map_encoder...
                    # 我们这里做简单的字符串匹配
                    
                    # 移除可能的 model. 或 language_model. 前缀，找到 map_encoder 之后的部分
                    if "map_encoder." not in name:
                        continue
                        
                    suffix = name.split("map_encoder.")[-1]
                    
                    # 2. 递归查找 self.map_encoder 中的参数
                    try:
                        sub_mod = self.map_encoder
                        sub_names = suffix.split('.')
                        for sub_name in sub_names[:-1]:
                            sub_mod = getattr(sub_mod, sub_name)
                        param = getattr(sub_mod, sub_names[-1])
                        
                        # 3. 加载权重 (注意设备转换)
                        param.data.copy_(loaded_weight.to(param.device))
                        print(f"✅ Loaded Custom Weight: {name}")
                    except AttributeError:
                        print(f"⚠️ Warning: Checkpoint contains {name} but model does not match.")
                    
                    # 【关键】：不 yield 这个权重，这样父类就看不到它了
                    continue
                
                # 不是 map_encoder 的权重，原样抛出给父类
                yield name, loaded_weight

        # 将过滤后的迭代器传给父类
        super().load_weights(filter_weights(weights))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list,
        attn_metadata,
        intermediate_tensors=None,
        **kwargs # 这里会接收到 multimodal 的数据
    ):
        # 1. 获取 inputs_embeds (此时是纯文本的 embedding)
        # vLLM 的 Qwen2-VL 父类通常不暴露单独的 get_input_embeddings 方法供外部调用来做替换
        # 但 Qwen2_5_VLForConditionalGeneration 内部 logic 稍微复杂。
        
        # 更好的方式是：在调用父类 forward 之前，拦截 input_ids 并准备 embedding，
        # 但 vLLM 的架构中，forward 往往直接进 model.forward。
        
        # 我们查看 vLLM 源码，Qwen2-VL 的 forward 逻辑主要是计算 inputs_embeds 然后传入 model
        
        # 【关键 Hack】：vLLM 处理多模态通常在 InputMapper 阶段，或者在 Model 内部处理 pixel_values
        # kwargs 中应该包含 'pixel_values_maps'，前提是我们通过 input 处理传进来了
        
        pixel_values_maps = kwargs.get("pixel_values_maps", None)
        
        # 如果没有 map 输入，直接调用父类
        if pixel_values_maps is None:
            return super().forward(input_ids, positions, kv_caches, attn_metadata, intermediate_tensors, **kwargs)

        # 获取文本 Embedding (调用父类 model 的 embed_tokens)
        inputs_embeds = self.model.embed_tokens(input_ids)

        # 计算 Map Embedding
        # 确保数据在正确的设备和类型
        pixel_values_maps = pixel_values_maps.to(inputs_embeds.device, inputs_embeds.dtype)
        map_embeds = self.map_encoder(pixel_values_maps) # [batch, token_num, dim]

        # 替换 Embedding
        # 注意：vLLM 的 input_ids 在 forward 时通常已经被 flatten (batch 维度被展平)，除非是 profiling 阶段
        # 但 mask 逻辑依然适用
        
        map_mask = (input_ids == self.featmap_pad_token_id)
        
        # 这里需要非常小心：masked_scatter 需要 tensor 形状匹配
        # vLLM forward 中的 input_ids 形状可能是 [total_tokens] 而不是 [batch, seq_len]
        # map_embeds 形状是 [batch, num_map_tokens, dim] -> 需要 flatten 匹配 map_mask
        
        if map_mask.any():
            # 展平 map_embeds 以匹配 input_ids 的 flatten 结构
            # 这假设 input_ids 中的 map token 顺序与 map_embeds 中的 batch 顺序一致
            # 在 vLLM 连续批处理中，通常是按请求顺序排列的，这里可能需要根据 attn_metadata 进行更复杂的索引
            # 这是一个简化的实现，假设 batch=1 或者 vLLM 没打乱顺序
            
            # 更加鲁棒的做法：
            # map_embeds: [B, N, D] -> [B*N, D]
            flat_map_embeds = map_embeds.view(-1, self.config.hidden_size)
            
            # 只取需要的数量 (防止 padding 不对齐)
            num_map_slots = map_mask.sum()
            if num_map_slots <= flat_map_embeds.shape[0]:
                inputs_embeds = inputs_embeds.masked_scatter(map_mask.unsqueeze(-1), flat_map_embeds[:num_map_slots])
        
        # 调用父类的 model forward，传入已经替换好的 inputs_embeds
        # 注意：我们需要绕过父类的 embed_tokens 调用。
        # vLLM 的 Qwen25VL implementation 中，self.model(...) 接受 inputs_embeds。
        # 如果我们看 Qwen2VLModel.forward，它优先使用 inputs_embeds
        
        hidden_states = self.model(
            input_ids=None, # 设为 None，强制使用 inputs_embeds
            positions=positions,
            kv_caches=kv_caches,
            attn_metadata=attn_metadata,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds, # 传入我们修改过的
            **kwargs
        )
        
        return self.compute_logits(hidden_states, sampling_metadata) # 伪代码，具体看 vLLM 版本