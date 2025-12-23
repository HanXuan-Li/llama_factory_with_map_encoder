import pdb
import torch
import torch.nn as nn
from typing import Optional, List, Union, Tuple
from torch.nn import CrossEntropyLoss
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLPreTrainedModel, GenerationMixin
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel, Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLCausalLMOutputWithPast
from transformers.processing_utils import Unpack


class MapEncoder(nn.Module):
    r"""Encode an M x N x C CLIP feature map into a single token embedding.

    - Adds learnable 2D positional embeddings to preserve spatial information
    - Projects to model hidden size
    - Mean pools spatially to one vector and applies layer norm
    """

    def __init__(self, map_height: int, map_width: int, in_dim: int, out_dim: int):
        super().__init__()
        self.map_height = map_height
        self.map_width = map_width
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.pos_embed = nn.Parameter(torch.zeros(1, map_height, map_width, in_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, map_feats: torch.Tensor) -> torch.Tensor:
        r"""map_feats: [bsz, H, W, C] or [bsz, L, C] with L=H*W.
        Returns: [bsz, out_dim] single map token.
        """
        if map_feats.dim() == 3:  # [B, L, C] -> [B, H, W, C]
            bsz, l, c = map_feats.shape
            if l != self.map_height * self.map_width:
                raise ValueError("Flattened map length does not match H*W.")
            map_feats = map_feats.view(bsz, self.map_height, self.map_width, c)

        if map_feats.size(-1) != self.in_dim:
            raise ValueError("Input feature dim mismatch: expected {}, got {}".format(self.in_dim, map_feats.size(-1)))

        x = map_feats + self.pos_embed.to(map_feats.dtype).to(map_feats.device)
        x = self.proj(x)  # [B, H, W, D]
        x = x.mean(dim=(1, 2))  # [B, D]
        x = self.norm(x)
        return x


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

        # Initialize weights and apply final processing
        self.post_init()

        # init map encoder
        self.map_encoder = MapEncoder(
            map_height=256,
            map_width=256,
            in_dim=512,
            out_dim=config.hidden_size
        )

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
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        # pdb.set_trace()
        if pixel_values_maps is not None:
            map_embeds = self.map_encoder(pixel_values_maps)
            # concat map embeds to the end of inputs_embeds (before <PAD> token)
            pad_token_id = self.config.pad_token_id
            pad_token_index = (input_ids == pad_token_id).sum().item()
            inputs_embeds = torch.cat([inputs_embeds[:pad_token_index], map_embeds, inputs_embeds[pad_token_index:]], dim=0)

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


# NOTE: monkey patching
def apply_monkey_patches():
    Qwen2_5_VLModel.__init__ = CustomQwen2_5_VLModel.__init__
    Qwen2_5_VLModel.forward = CustomQwen2_5_VLModel.forward
    print('✅ Applied monkey patches to Qwen2_5_VLModel.')
    return True