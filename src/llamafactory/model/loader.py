# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from typing import TYPE_CHECKING, Any, Optional, TypedDict

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoModelForTextToWaveform,
    AutoModelForVision2Seq,
    AutoProcessor,
    AutoTokenizer,
)
from trl import AutoModelForCausalLMWithValueHead

from ..extras import logging
from ..extras.misc import count_parameters, skip_check_imports, try_download_model_from_other_hub
from .adapter import init_adapter
from .model_utils.ktransformers import load_kt_pretrained_model
from .model_utils.liger_kernel import apply_liger_kernel
from .model_utils.misc import register_autoclass
from .model_utils.mod import convert_pretrained_model_to_mod, load_mod_pretrained_model
from .model_utils.unsloth import load_unsloth_pretrained_model
from .model_utils.valuehead import load_valuehead_params
from .patcher import patch_config, patch_model, patch_processor, patch_tokenizer, patch_valuehead_model


if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

    from ..hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class TokenizerModule(TypedDict):
    tokenizer: "PreTrainedTokenizer"
    processor: Optional["ProcessorMixin"]


def _get_init_kwargs(model_args: "ModelArguments") -> dict[str, Any]:
    r"""Get arguments to load config/tokenizer/model.

    Note: including inplace operation of model_args.
    """
    skip_check_imports()
    model_args.model_name_or_path = try_download_model_from_other_hub(model_args)
    return {
        "trust_remote_code": model_args.trust_remote_code,
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.hf_hub_token,
    }


def load_tokenizer(model_args: "ModelArguments") -> "TokenizerModule":
    r"""Load pretrained tokenizer and optionally loads processor.

    Note: including inplace operation of model_args.
    """
    init_kwargs = _get_init_kwargs(model_args)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=model_args.use_fast_tokenizer,
            split_special_tokens=model_args.split_special_tokens,
            padding_side="right",
            **init_kwargs,
        )
    except ValueError:  # try another one
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=not model_args.use_fast_tokenizer,
            padding_side="right",
            **init_kwargs,
        )
    except Exception as e:
        raise OSError("Failed to load tokenizer.") from e

    patch_tokenizer(tokenizer, model_args)

    try:
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            use_fast=model_args.use_fast_tokenizer,
            **init_kwargs,
        )
    except ValueError:  # try another one
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            use_fast=not model_args.use_fast_tokenizer,
            **init_kwargs,
        )
    except Exception as e:
        logger.info_rank0(f"Failed to load processor: {e}.")
        processor = None

    # Avoid load tokenizer, see:
    # https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/auto/processing_auto.py#L324
    if processor is not None and "Processor" not in processor.__class__.__name__:
        logger.debug("The loaded processor is not an instance of Processor. Dropping it.")
        processor = None

    if processor is not None:
        patch_processor(processor, tokenizer, model_args)

    return {"tokenizer": tokenizer, "processor": processor}


def load_config(model_args: "ModelArguments") -> "PretrainedConfig":
    r"""Load model config."""
    init_kwargs = _get_init_kwargs(model_args)
    return AutoConfig.from_pretrained(model_args.model_name_or_path, **init_kwargs)


def load_model(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool = False,
    add_valuehead: bool = False,
) -> "PreTrainedModel":
    r"""Load pretrained model."""
    init_kwargs = _get_init_kwargs(model_args)
    config = load_config(model_args)
    patch_config(config, tokenizer, model_args, init_kwargs, is_trainable)
    apply_liger_kernel(config, model_args, is_trainable, require_logits=(finetuning_args.stage not in ["pt", "sft"]))

    model = None
    lazy_load = False
    if model_args.use_kt:
        from ktransformers.sft.monkey_patch_torch_module import install_patch

        install_patch()
        model = load_kt_pretrained_model(config, model_args)
    elif model_args.use_unsloth:
        if model_args.adapter_name_or_path is not None:
            lazy_load = True
        elif is_trainable:
            model = load_unsloth_pretrained_model(config, model_args, finetuning_args)

    if model is None and not lazy_load:
        init_kwargs["config"] = config
        init_kwargs["pretrained_model_name_or_path"] = model_args.model_name_or_path

        if model_args.mixture_of_depths == "load":
            model = load_mod_pretrained_model(**init_kwargs)
        else:
            if type(config) in AutoModelForImageTextToText._model_mapping.keys():  # image-text
                load_class = AutoModelForImageTextToText
            elif type(config) in AutoModelForVision2Seq._model_mapping.keys():  # image-text
                load_class = AutoModelForVision2Seq
            elif type(config) in AutoModelForSeq2SeqLM._model_mapping.keys():  # audio-text
                load_class = AutoModelForSeq2SeqLM
            elif type(config) in AutoModelForTextToWaveform._model_mapping.keys():  # audio hack for qwen omni
                load_class = AutoModelForTextToWaveform
            else:
                load_class = AutoModelForCausalLM

            if model_args.train_from_scratch:
                model = load_class.from_config(config, trust_remote_code=model_args.trust_remote_code)
            else:
                # # Debug: check map_encoder params before from_pretrained
                # _tmp_model_before = load_class.from_config(config, trust_remote_code=model_args.trust_remote_code)
                # # capture map_encoder parameters if the architecture has one
                # if hasattr(_tmp_model_before, "language_model") and hasattr(_tmp_model_before.language_model, "map_encoder"):
                #     _before_params = {k: v.clone() for k, v in _tmp_model_before.language_model.map_encoder.named_parameters()}
                #     print(f"[DEBUG] map_encoder has {len(_before_params)} params before from_pretrained")
                # else:
                #     _before_params = None
                #     print("[DEBUG] map_encoder not found before from_pretrained")

                # # also capture visual encoder parameters if present, since we may want
                # # to verify that loading doesn't unexpectedly modify them
                # if hasattr(_tmp_model_before, "visual"):
                #     _before_visual = {k: v.clone() for k, v in _tmp_model_before.visual.named_parameters()}
                #     print(f"[DEBUG] visual encoder has {_before_visual.__len__()} params before from_pretrained")
                # else:
                #     _before_visual = None
                #     print("[DEBUG] visual encoder not found before from_pretrained")

                # # 打印第一个参数的前 5 个数值
                # if _before_params:
                #     first_key = list(_before_params.keys())[0]
                #     print(f"[DEBUG] Raw values before: {_before_params[first_key].flatten()[:5]}")
                # del _tmp_model_before

                model = load_class.from_pretrained(**init_kwargs)
                # print(f"!!!{init_kwargs}")

                if getattr(model.config, "model_type", None) in ["qwen2_5_omni", "qwen3_omni_moe"]:
                    model = getattr(model, "thinker")
                # # xinyi: 为了训练，如果inference，切记模型路径里没有这个名字
                # if "Qwen2.5-VL-7B-Instruct" in model_args.model_name_or_path:
                #     # 1. 获取已经加载了预训练权重的 visual encoder 的状态字典
                #     visual_state_dict = model.visual.state_dict()

                #     # 2. 将状态字典加载到新模态的 map encoder 中
                #     # 使用 strict=True 可以顺便帮你校验两者的网络结构、参数名和维度是否100%匹配
                #     model.model.language_model.map_encoder.load_state_dict(visual_state_dict, strict=True)
                #     print(f"Warning: load map encoder state dict from visual.")
                #     # 验证
                #     # # 获取两者第一个参数的张量
                #     # visual_first_param = next(model.visual.parameters())
                #     # map_first_param = next(model.language_model.map_encoder.parameters())

                #     # # 1. 验证数值是否一致（应该输出 True）
                #     # print("!!!数值是否相等:", torch.equal(visual_first_param, map_first_param))

                #     # # 2. 验证内存地址是否独立（应该输出 False，证明它们是不同的对象）
                #     # print("是否是同一个对象:", visual_first_param is map_first_param)

                # else:
                #     import torch

                #     def get_submodule_and_name(model, path):
                #         """根据路径字符串定位到最底层的 module 和参数名"""
                #         parts = path.split('.')
                #         curr = model
                #         # 遍历到倒数第二层
                #         for part in parts[:-1]:
                #             if part.isdigit():
                #                 curr = curr[int(part)] # 处理 Sequential 或 ModuleList
                #             else:
                #                 curr = getattr(curr, part)
                #         return curr, parts[-1]

                #     # Debug: check map_encoder params after from_pretrained
                #     if _before_params is not None and hasattr(model, "language_model") and hasattr(model.language_model, "map_encoder"):
                #         _after_params = dict(model.language_model.map_encoder.named_parameters())
                #         changed, unchanged = 0, 0
                #         for k in _before_params:
                #             if k in _after_params:
                #                 if torch.equal(_before_params[k].to(_after_params[k].device), _after_params[k]):
                #                     unchanged += 1
                #                     # load model.language_model.map_encoder k weight from model.visual k weight, so they are expected to be the same, hence count as unchanged
                #                     # import pdb; pdb.set_trace()
                #                     # with torch.no_grad():
                #                     #     # 定位目标端
                #                     #     target_mod, target_name = get_submodule_and_name(model.language_model.map_encoder, k)
                #                     #     # 定位来源端
                #                     #     source_mod, source_name = get_submodule_and_name(model.visual, k)
                                        
                #                     #     # 获取参数对象并进行拷贝
                #                     #     source_param = getattr(source_mod, source_name)
                #                     #     target_param = getattr(target_mod, target_name)
                                        
                #                     #     target_param.copy_(source_param)

                #                     # print(f"[DEBUG] map_encoder param unchanged: {k}")
                #                 else:
                #                     # import pdb; pdb.set_trace()
                #                     changed += 1
                #                     # print(f"[DEBUG] map_encoder param changed: {k}")
                #             else:
                #                 print(f"[DEBUG] map_encoder param missing after load: {k}")
                #         print(f"[DEBUG] map_encoder params after from_pretrained: changed={changed}, unchanged={unchanged}")
                #     else:
                #         print("[DEBUG] map_encoder not found after from_pretrained")

                #     # and do the same comparison for visual encoder if we captured it
                #     if _before_visual is not None and hasattr(model, "visual"):
                #         _after_visual = dict(model.visual.named_parameters())
                #         v_changed, v_unchanged = 0, 0
                #         for k in _before_visual:
                #             if k in _after_visual:
                #                 # print(f"[DEBUG]: {_after_visual[k]}")
                #                 if torch.equal(_before_visual[k].to(_after_visual[k].device), _after_visual[k]):
                #                     v_unchanged += 1
                #                     # print(f"[DEBUG] visual encoder param unchanged: {k}")
                #                 else:
                #                     v_changed += 1
                #                     # print(f"[DEBUG] visual encoder param changed: {k}")
                #             else:
                #                 pass
                #                 # print(f"[DEBUG] visual encoder param missing after load: {k}")
                #         print(f"[DEBUG] visual encoder params after from_pretrained: changed={v_changed}, unchanged={v_unchanged}")
                #     elif _before_visual is None:
                #         print("[DEBUG] visual encoder not found or not captured before from_pretrained")

                #     import torch
                
                #     # Initialize our Trainer
                #     # Debug: check if model.visual and model.language_model.map_encoder share parameters
                #     if hasattr(model, "visual") and hasattr(model, "language_model") and hasattr(model.language_model, "map_encoder"):
                #         # Check if parameters are the same object (same memory address)
                #         visual_params = list(model.visual.parameters())
                #         map_params = list(model.language_model.map_encoder.parameters())
                        
                #         print(f"[DEBUG] Visual encoder has {len(visual_params)} parameters")
                #         print(f"[DEBUG] Map encoder has {len(map_params)} parameters")
                        
                #         # Check if they have the same number of parameters
                #         if len(visual_params) == len(map_params):
                #             same_address_count = 0
                #             different_address_count = 0
                #             same_value_count = 0
                #             different_value_count = 0
                            
                #             for i, (v_param, m_param) in enumerate(zip(visual_params, map_params)):
                #                 # Check if same object (memory address)
                #                 if v_param is m_param:
                #                     same_address_count += 1
                #                     # print(f"[DEBUG] Parameter {i}: SAME memory address")
                #                 else:
                #                     different_address_count += 1
                #                     # print(f"[DEBUG] Parameter {i}: DIFFERENT memory address")
                                
                #                 # Check if same values
                #                 if torch.equal(v_param, m_param):
                #                     same_value_count += 1
                #                     # print(f"[DEBUG] Parameter {i}: SAME values")
                #                 else:
                #                     different_value_count += 1
                #                     # print(f"[DEBUG] Parameter {i}: DIFFERENT values")
                            
                #             print(f"[DEBUG] Summary: Same address: {same_address_count}, Different address: {different_address_count}")
                #             print(f"[DEBUG] Summary: Same values: {same_value_count}, Different values: {different_value_count}")
                            
                #             # Check if training will update parameters to the same place
                #             if same_address_count > 0:
                #                 print("[WARNING] Some parameters share the same memory address! Training may update parameters to the same place.")
                #             else:
                #                 print("[INFO] All parameters have different memory addresses. Training will update parameters independently.")
                #         else:
                #             print("[WARNING] Visual and map encoders have different number of parameters")
                #     else:
                #         print("[DEBUG] Model does not have both visual and map_encoder components")

        if model_args.mixture_of_depths == "convert":
            model = convert_pretrained_model_to_mod(model, config, model_args)

    if not lazy_load:
        patch_model(model, tokenizer, model_args, is_trainable, add_valuehead)
        register_autoclass(config, model, tokenizer)

    model = init_adapter(config, model, model_args, finetuning_args, is_trainable)

    if add_valuehead:
        model = AutoModelForCausalLMWithValueHead.from_pretrained(model)
        patch_valuehead_model(model)

        if model_args.adapter_name_or_path is not None:
            vhead_path = model_args.adapter_name_or_path[-1]
        else:
            vhead_path = model_args.model_name_or_path

        vhead_params = load_valuehead_params(vhead_path, model_args)
        if vhead_params is not None:
            model.load_state_dict(vhead_params, strict=False)
            logger.info_rank0(f"Loaded valuehead from checkpoint: {vhead_path}")

    if not is_trainable:
        model.requires_grad_(False)
        for param in model.parameters():
            if param.data.dtype == torch.float32 and model_args.compute_dtype != torch.float32:
                param.data = param.data.to(model_args.compute_dtype)

        model.eval()
    else:
        model.train()

    # Borrowing the kernel plugins ability of v1 to temporarily apply the NPU fusion operator to v0,
    # it is turned off by default, and can be discarded after the transition period ends.
    if model_args.use_v1_kernels and is_trainable:
        logger.warning_rank0(
            "You are try to using future feature about kernels, please note that this feature "
            "is not supported for all models. If get any error, please disable this feature, or report the issue."
        )
        from ..v1.plugins.model_plugins.kernels.registry import apply_available_kernels

        model = apply_available_kernels(model)

    trainable_params, all_param = count_parameters(model)
    if is_trainable:
        param_stats = (
            f"trainable params: {trainable_params:,} || "
            f"all params: {all_param:,} || trainable%: {100 * trainable_params / all_param:.4f}"
        )
    else:
        param_stats = f"all params: {all_param:,}"

    logger.info_rank0(param_stats)

    if model_args.print_param_status and int(os.getenv("LOCAL_RANK", "0")) == 0:
        for name, param in model.named_parameters():
            print(f"name: {name}, dtype: {param.dtype}, device: {param.device}, trainable: {param.requires_grad}")

    return model
