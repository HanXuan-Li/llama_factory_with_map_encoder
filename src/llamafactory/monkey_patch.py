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
        self.language_model.map_encoder = Qwen2_5_VisionTransformerPretrainedModel._from_config(config.vision_config)
        
        # Initialize weights and apply final processing
        self.post_init()

        # temp
        self.featmap_bos_token_id = 151665
        self.featmap_eos_token_id = 151666
        self.featmap_pad_token_id = 151667

    def get_image_features(
        self, 
        pixel_values: torch.FloatTensor, 
        image_grid_thw: Optional[torch.LongTensor] = None,
        input_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ):
        pixel_values = pixel_values.type(self.visual.dtype)
        # print("!!!!!!!!!!")


        # 1. 核心修复：所有图片无差别地通过两个 Encoder
        # 这样所有 Rank 都会同时触发 visual 和 map_encoder 的参数全量收集（All-gather）
        # 无论这个 batch 里的图片逻辑上该去哪，通讯序列都对齐了
        all_visual_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        all_map_embeds = self.language_model.map_encoder(pixel_values, grid_thw=image_grid_thw)

        # import torch
    
        # # Initialize our Trainer
        # # Debug: check if model.visual and model.language_model.map_encoder share parameters
        # if hasattr(self, "visual") and hasattr(self, "language_model") and hasattr(self.language_model, "map_encoder"):
        #     # Check if parameters are the same object (same memory address)
        #     visual_named_params = list(self.visual.named_parameters())
        #     map_named_params = list(self.language_model.map_encoder.named_parameters())
            
        #     print(f"[DEBUG] Visual encoder has {len(visual_named_params)} parameters")
        #     print(f"[DEBUG] Map encoder has {len(map_named_params)} parameters")
            
        #     # Check if they have the same number of parameters
        #     if len(visual_named_params) == len(map_named_params):
        #         same_address_count = 0
        #         different_address_count = 0
        #         same_value_count = 0
        #         different_value_count = 0
                
        #         for i, ((v_name, v_param), (m_name, m_param)) in enumerate(zip(visual_named_params, map_named_params)):
        #             # Check if same object (memory address)
        #             if v_param is m_param:
        #                 same_address_count += 1
        #                 # print(f"[DEBUG] Parameter {i}: SAME memory address")
        #             else:
        #                 different_address_count += 1
        #                 # print(f"[DEBUG] Parameter {i}: DIFFERENT memory address")
                    
        #             # Check if same values
        #             if torch.equal(v_param, m_param):
        #                 same_value_count += 1
        #                 # print(f"[DEBUG] Parameter {i}: SAME values")
        #             else:
        #                 different_value_count += 1
        #                 # print(f"[DEBUG] Parameter {i}: DIFFERENT values")
        #                 # 打印参数名称
        #                 # print(f"[DEBUG] Parameter {i}: Visual param name: {v_name}, Map param name: {m_name}")
                
        #         print(f"[DEBUG] Summary: Same address: {same_address_count}, Different address: {different_address_count}")
        #         print(f"[DEBUG] Summary: Same values: {same_value_count}, Different values: {different_value_count}")
                
        #         # Check if training will update parameters to the same place
        #         if same_address_count > 0:
        #             print("[WARNING] Some parameters share the same memory address! Training may update parameters to the same place.")
        #         else:
        #             print("[INFO] All parameters have different memory addresses. Training will update parameters independently.")
        #     else:
        #         print(f"[WARNING] Visual and map encoders have different number of parameters")
        # else:
        #     print("[DEBUG] Model does not have both visual and map_encoder components")

        # # 统计map encoder中权重全为0或1的比重
        # if hasattr(self.language_model, "map_encoder"):
        #     map_params = list(self.language_model.map_encoder.parameters())
        #     binary_count = 0
        #     total_count = 0
        #     for param in map_params:
        #         if param.numel() == 0:
        #             continue
        #         total_count += 1
        #         p = param.detach().float().cpu().numpy()
        #         import numpy as np
        #         unique_vals = np.unique(p)
        #         if set(unique_vals).issubset({0.0, 1.0}):
        #             binary_count += 1
        #     ratio = binary_count / total_count * 100 if total_count > 0 else 0.0
        #     print(f"[DEBUG] Map encoder binary weight stats: {binary_count}/{total_count} params are all-0-or-1 ({ratio:.1f}%)")

        # if hasattr(self, "visual"):
        #     map_params = list(self.visual.parameters())
        #     binary_count = 0
        #     total_count = 0
        #     for param in map_params:
        #         if param.numel() == 0:
        #             continue
        #         total_count += 1
        #         p = param.detach().float().cpu().numpy()
        #         import numpy as np
        #         unique_vals = np.unique(p)
        #         if set(unique_vals).issubset({0.0, 1.0}):
        #             binary_count += 1
        #     ratio = binary_count / total_count * 100 if total_count > 0 else 0.0
        #     print(f"[DEBUG] Visual encoder binary weight stats: {binary_count}/{total_count} params are all-0-or-1 ({ratio:.1f}%)")

        # 1.2. 【关键修复】强制将两个模块都挂载到计算图上
        # 哪怕某个模块没被选中，也要让它的梯度为 0 地参与运算
        # 这样所有 Rank 在反向传播时都会经过这两个模块
        dummy_loss = (all_visual_embeds.mean() * 0.0) + (all_map_embeds.mean() * 0.0)

        # 2. 准备切分索引（这部分逻辑保持不变，因为不涉及分布式通讯）
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()

        # 将结果按图片切开，变成 List[Tensor]
        visual_list = torch.split(all_visual_embeds, split_sizes, dim=0)
        map_list = torch.split(all_map_embeds, split_sizes, dim=0)

        # 3. 动态推测每条数据的图片数量分布
        # (这部分逻辑保持你的 mask 检测不变)
        if input_ids is not None:
            mask = input_ids == self.config.image_token_id
            padded_mask = torch.cat([torch.zeros((mask.shape[0], 1), dtype=torch.bool, device=mask.device), mask], dim=1)
            is_image_start = (~padded_mask[:, :-1]) & padded_mask[:, 1:]
            images_per_sample = is_image_start.sum(dim=1).tolist()
        else:
            images_per_sample = [image_grid_thw.shape[0]]
        # print("images_per_sample", images_per_sample)

        # 4. 路由选择：不再计算，只是从刚才算好的 list 里取值
        all_image_embeds = []
        image_idx = 0
        for num_images in images_per_sample:
            if num_images == 0: continue
            
            if num_images == 2:
                # 第一张取 visual，第二张取 map
                all_image_embeds.append(visual_list[image_idx])
                all_image_embeds.append(map_list[image_idx + 1])
                image_idx += 2
            elif num_images == 1:
                # 只有一张图取 map
                all_image_embeds.append(map_list[image_idx])
                image_idx += 1
            else:
                raise ValueError(f"Unexpected number of images: {num_images}")
        if image_idx != len(visual_list) or image_idx != len(map_list):
            raise ValueError("Mismatch between expected and actual number of images processed.")
                
        # 5. 最后把那个 dummy_loss 悄悄加回去
        # 这样最终返回的每一个 Tensor 都包含了两个模块的梯度路径
        final_embeds = []
        for x in all_image_embeds:
            final_embeds.append(x + dummy_loss)
        return final_embeds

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
        map_grid_thw: Optional[torch.LongTensor] = None, # xinyi: TODO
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
                
        # print(f"!!!!{self.language_model.map_encoder.blocks[0].attn.qkv.weight}")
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
            image_embeds = self.get_image_features(pixel_values, image_grid_thw, input_ids)   # ([81, 3584])
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)   # [81, 3584]
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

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
        map_grid_thw=None,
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
        model_inputs["map_grid_thw"] = map_grid_thw
        return model_inputs

# NOTE: monkey patching
def apply_monkey_patches():
    Qwen2_5_VLModel.__init__ = CustomQwen2_5_VLModel.__init__
    Qwen2_5_VLModel.forward = CustomQwen2_5_VLModel.forward
    Qwen2_5_VLModel.get_image_features = CustomQwen2_5_VLModel.get_image_features
    Qwen2_5_VLForConditionalGeneration.prepare_inputs_for_generation = CustomQwen2_5_VLForConditionalGeneration.prepare_inputs_for_generation
    Qwen2_5_VLForConditionalGeneration.get_image_features = CustomQwen2_5_VLModel.get_image_features
    print('✅ Applied monkey patches to Qwen2_5_VLModel.')
    return True