import pdb
import torch
import torch.nn as nn
from typing import Optional, List, Union, Tuple
from torch.nn import CrossEntropyLoss
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLPreTrainedModel, GenerationMixin
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel, Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLCausalLMOutputWithPast, Qwen2_5_VLForConditionalGeneration
from transformers.processing_utils import Unpack
import torch.nn.functional as F
import numpy as np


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


from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLModelOutputWithPast,
    Cache,
    TransformersKwargs,
    is_torchdynamo_compiling,
    Qwen2_5_VLTextModel
)

class CustomQwen2_5_VLModel(Qwen2_5_VLPreTrainedModel):
    def __init__(self, config):
        super(Qwen2_5_VLPreTrainedModel, self).__init__(config)
        self.visual = Qwen2_5_VisionTransformerPretrainedModel._from_config(config.vision_config)
        self.language_model = Qwen2_5_VLTextModel._from_config(config.text_config)
        self.rope_deltas = None  # cache rope_deltas here

        # init map encoder
        # xinyi: 训练的时候用self.map_encoder，测试的时候用self.language_model.map_encoder（maybe可以尝试训练时候也用self.language_model.map_encoder）
        self.language_model.map_encoder = MapEncoder(
            map_height=320,
            map_width=320,
            in_dim=512,
            out_dim=config.hidden_size,
            token_num=324
        )

        # Initialize weights and apply final processing
        self.post_init()

        # temp
        self.featmap_bos_token_id = 151665
        self.featmap_eos_token_id = 151666
        self.featmap_pad_token_id = 151667

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_maps: Optional[torch.FloatTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen2_5_VLModelOutputWithPast]:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        second_per_grid_ts (`torch.Tensor` of shape `(num_videos)`, *optional*):
            The time interval (in seconds) for each grid along the temporal dimension in the 3D position IDs.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # import sys, pdb
        # pdb.Pdb(stdin=sys.__stdin__, stdout=sys.__stdout__).set_trace()

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)    # [B,808,3584]

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)   # ([81, 3584])
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)   # [81, 3584]
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_maps is not None and (input_ids == self.featmap_pad_token_id).sum().item(): # xinyi: not sure
            # concat map embeds to the end of inputs_embeds (before <PAD> token)
            # TODO: 找到input_ids中featmap_bos_token_id等的位置，得到mask，再将inputs_embeds中对应位置替换为inputs_embeds（[bsz, token_num, out_dim]）
            # xinyi: 训练的时候用self.map_encoder，测试的时候用self.language_model.map_encoder（maybe可以尝试训练时候也用self.language_model.map_encoder）
            map_embeds = self.language_model.map_encoder(pixel_values_maps) 
            map_embeds = map_embeds.to(inputs_embeds.device, inputs_embeds.dtype)

            # 2. 创建掩码以找到 input_ids 中地图占位符的位置
            # 假设你的 input_ids 中使用 featmap_pad_token_id 作为占位符
            # 如果你的逻辑是一个 map 对应一个 pad token，直接匹配即可
            map_mask = (input_ids == self.featmap_pad_token_id)

            # 3. 健壮性检查 (可选)
            # 确保找到的 PAD 数量与 map_encoder 输出的特征数量一致
            num_found_pads = map_mask[0].sum().item()
            num_input_maps = map_embeds.size(1)
            # print(image_embeds.shape)
            if num_found_pads != num_input_maps:
                print(num_found_pads, num_input_maps)
                # 在某些情况下（如推理时），可能存在输入了地图但 prompt 里没放占位符的错误
                pdb.set_trace()
                raise ValueError(f"Found {num_found_pads} map pad tokens, but got {num_input_maps} map features.")

            # 4. 替换 embedding
            # masked_scatter 会将 map_embeds 里的元素按顺序填入 inputs_embeds 中 map_mask 为 True 的地方
            inputs_embeds = inputs_embeds.masked_scatter(map_mask.unsqueeze(-1), map_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do asssisted decoding
            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                    attention_mask=attention_mask,
                )
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1)
                if cache_position is not None:
                    delta = (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                else:
                    delta = torch.zeros((batch_size, seq_length), device=inputs_embeds.device)
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=1)
                position_ids = position_ids + delta.to(position_ids.device)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        output = Qwen2_5_VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )
        return output if return_dict else output.to_tuple()

class CustomQwen2_5_VLForConditionalGeneration(Qwen2_5_VLPreTrainedModel, GenerationMixin):
    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        pixel_values_maps=None,
        image_grid_thw=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model
        model_inputs = super(Qwen2_5_VLPreTrainedModel, self).prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            use_cache=use_cache,
            **kwargs,
        )

        # Qwen2-5-VL position_ids are prepared with rope_deltas
        if position_ids is None:
            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do assisted decoding
            if cache_position[0] == 0 or self.model.rope_deltas is None:
                vision_positions, rope_deltas = self.model.get_rope_index(
                    model_inputs.get("input_ids", None),
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                    attention_mask=attention_mask,
                )
                self.model.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            elif "position_ids" in model_inputs:
                batch_size, seq_length = model_inputs["position_ids"].shape
                device = model_inputs["position_ids"].device
                position_ids = torch.arange(seq_length, device=device)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1)
                delta = cache_position[0] + self.model.rope_deltas
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                vision_positions = position_ids + delta.expand_as(position_ids)

            # Concatenate "text + vision" positions into [4, bs, seq-len]
            text_positions = model_inputs["position_ids"][None, ...]
            model_inputs["position_ids"] = torch.cat([text_positions, vision_positions], dim=0)

        if cache_position[0] != 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None
        
        # Note: add maps
        model_inputs["pixel_values_maps"] = pixel_values_maps
        return model_inputs

# NOTE: monkey patching
def apply_monkey_patches():
    Qwen2_5_VLModel.__init__ = CustomQwen2_5_VLModel.__init__
    Qwen2_5_VLModel.forward = CustomQwen2_5_VLModel.forward
    Qwen2_5_VLForConditionalGeneration.prepare_inputs_for_generation = CustomQwen2_5_VLForConditionalGeneration.prepare_inputs_for_generation
    print('✅ Applied monkey patches to Qwen2_5_VLModel.')
    return True