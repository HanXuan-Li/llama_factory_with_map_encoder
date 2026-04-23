#!/usr/bin/env python3
"""
分析Qwen2.5-VL模型结构，统计model.map_encoder下面的key数量
"""

import json
import os
import numpy as np
from pathlib import Path

def check_binary_weights(tensor):
    """检查张量是否只包含0或1"""
    unique_values = np.unique(tensor)
    return set(unique_values).issubset({0, 1})

def analyze_map_encoder_binary_weights(model_dir, map_encoder_keys, weight_map):
    """分析map_encoder权重中只包含0或1的参数"""
    try:
        import safetensors
        from safetensors import safe_open
        import torch
    except ImportError:
        print("警告：需要安装safetensors和torch库来检查权重值")
        print("请运行: pip install safetensors torch")
        return
    
    print("\n检查map_encoder权重中只包含0或1的参数:")
    print("-" * 80)
    
    # 按权重文件分组map_encoder参数
    file_to_keys = {}
    for key in map_encoder_keys:
        weight_file = weight_map[key]
        if weight_file not in file_to_keys:
            file_to_keys[weight_file] = []
        file_to_keys[weight_file].append(key)
    
    binary_count = 0
    total_checked = 0
    
    for weight_file, keys in file_to_keys.items():
        weight_path = model_dir / weight_file
        if not weight_path.exists():
            print(f"警告：权重文件不存在: {weight_path}")
            continue
        
        try:
            with safe_open(weight_path, framework="pt") as f:
                for key in keys:
                    if key not in f.keys():
                        print(f"警告：参数 {key} 不在权重文件中")
                        continue
                    
                    try:
                        # 尝试获取张量
                        tensor = f.get_tensor(key)
                        total_checked += 1
                        
                        # 处理BFloat16数据类型
                        if tensor.dtype == torch.bfloat16:
                            # 将BFloat16转换为Float32
                            tensor = tensor.float()
                        
                        # 检查是否只包含0或1
                        is_binary = check_binary_weights(tensor.numpy())
                        
                        if is_binary:
                            binary_count += 1
                            # print(f"✓ {key}: 只包含0或1 (形状: {tensor.shape}, 大小: {tensor.numel()})")
                        else:
                            unique_values = np.unique(tensor.numpy())
                            # print(f"✗ {key}: 包含其他值 {unique_values[:5]}... (形状: {tensor.shape})")
                            
                    except Exception as e:
                        print(f"错误：处理参数 {key} 失败: {e}")
                        continue
                        
        except Exception as e:
            print(f"错误：加载权重文件 {weight_file} 失败: {e}")
    
    print(f"\n检查结果统计:")
    print(f"- 总共检查了 {total_checked} 个map_encoder参数")
    print(f"- 其中 {binary_count} 个参数只包含0或1")
    if total_checked > 0:
        print(f"- 二进制参数占比: {binary_count/total_checked*100:.1f}%")
    else:
        print(f"- 二进制参数占比: 0.0%")

def compare_map_encoder_and_visual_weights(model_dir, weight_map):
    """比较language_model.map_encoder和visual部分的权重相似性"""
    try:
        import safetensors
        from safetensors import safe_open
        import torch
        from tqdm import tqdm
    except ImportError:
        print("警告：需要安装safetensors、torch和tqdm库来比较权重值")
        print("请运行: pip install safetensors torch tqdm")
        return
    
    print("\n比较language_model.map_encoder和visual部分的权重相似性:")
    print("=" * 80)
    
    # 获取language_model.map_encoder相关的key
    map_encoder_keys = [key for key in weight_map.keys() if key.startswith("model.map_encoder")]
    
    # 获取visual相关的key
    visual_keys = [key for key in weight_map.keys() if key.startswith("visual")]
    
    print(f"language_model.map_encoder参数数量: {len(map_encoder_keys)}")
    print(f"visual参数数量: {len(visual_keys)}")
    
    # 构建参数名映射关系（假设结构相同，只是前缀不同）
    mapping_pairs = []
    
    for map_key in map_encoder_keys:
        # 将model.map_encoder.xxx映射为visual.xxx
        visual_key = map_key.replace("model.map_encoder", "visual")
        if visual_key in visual_keys:
            mapping_pairs.append((map_key, visual_key))
    
    print(f"\n找到 {len(mapping_pairs)} 对对应的参数")
    
    if not mapping_pairs:
        print("未找到对应的参数对，可能结构不匹配")
        return
    
    identical_count = 0
    similar_count = 0
    different_count = 0
    
    # 按权重文件分组处理
    file_to_pairs = {}
    for map_key, visual_key in mapping_pairs:
        map_file = weight_map[map_key]
        visual_file = weight_map[visual_key]
        
        # 如果两个参数在同一个文件中，一起处理
        file_key = (map_file, visual_file)
        if file_key not in file_to_pairs:
            file_to_pairs[file_key] = []
        file_to_pairs[file_key].append((map_key, visual_key))
    
    print("\n开始比较权重值...")
    
    # 使用tqdm显示进度
    total_pairs = len(mapping_pairs)
    
    for (map_file, visual_file), pairs in file_to_pairs.items():
        map_path = model_dir / map_file
        visual_path = model_dir / visual_file
        
        if not map_path.exists() or not visual_path.exists():
            print(f"警告：权重文件不存在: {map_path} 或 {visual_path}")
            different_count += len(pairs)
            continue
        
        try:
            # 打开两个权重文件
            with safe_open(map_path, framework="pt") as map_f, safe_open(visual_path, framework="pt") as visual_f:
                for map_key, visual_key in tqdm(pairs, desc=f"处理文件 {map_file}", leave=False):
                    if map_key not in map_f.keys() or visual_key not in visual_f.keys():
                        print(f"\n警告：参数不存在: {map_key} 或 {visual_key}")
                        different_count += 1
                        continue
                    
                    try:
                        # 获取张量
                        map_tensor = map_f.get_tensor(map_key)
                        visual_tensor = visual_f.get_tensor(visual_key)
                        
                        # 处理BFloat16数据类型
                        if map_tensor.dtype == torch.bfloat16:
                            map_tensor = map_tensor.float()
                        if visual_tensor.dtype == torch.bfloat16:
                            visual_tensor = visual_tensor.float()
                        
                        # 检查形状是否相同
                        if map_tensor.shape != visual_tensor.shape:
                            # print(f"\n✗ {map_key} vs {visual_key}: 形状不同 ({map_tensor.shape} vs {visual_tensor.shape})")
                            different_count += 1
                            continue
                        
                        # 检查是否完全相同
                        if torch.equal(map_tensor, visual_tensor):
                            identical_count += 1
                            # 只显示前几个完全相同的参数，避免输出过多
                            # if identical_count <= 5:
                                # print(f"\n✓ {map_key} vs {visual_key}: 完全相同")
                        else:
                            # 计算相似度（余弦相似度）
                            map_flat = map_tensor.flatten()
                            visual_flat = visual_tensor.flatten()
                            
                            # 计算余弦相似度
                            cosine_sim = torch.nn.functional.cosine_similarity(
                                map_flat.unsqueeze(0), visual_flat.unsqueeze(0), dim=1
                            ).item()
                            
                            # 计算L2距离
                            l2_distance = torch.dist(map_tensor, visual_tensor, p=2).item()
                            
                            if cosine_sim > 0.99:  # 99%相似度
                                similar_count += 1
                                # 只显示前几个高度相似的参数
                                # if similar_count <= 5:
                                    # print(f"\n≈ {map_key} vs {visual_key}: 高度相似 (cosine={cosine_sim:.4f}, L2={l2_distance:.6f})")
                            else:
                                different_count += 1
                                # 只显示前几个不同的参数
                                # if different_count <= 5:
                                    # print(f"\n✗ {map_key} vs {visual_key}: 不同 (cosine={cosine_sim:.4f}, L2={l2_distance:.6f})")
                                
                    except Exception as e:
                        print(f"\n错误：比较参数 {map_key} 和 {visual_key} 失败: {e}")
                        different_count += 1
                        continue
                        
        except Exception as e:
            print(f"\n错误：加载权重文件失败: {e}")
            different_count += len(pairs)
    
    print(f"\n比较结果统计:")
    print(f"- 总共比较了 {len(mapping_pairs)} 对参数")
    print(f"- 完全相同: {identical_count} 对")
    print(f"- 高度相似: {similar_count} 对") 
    print(f"- 不同: {different_count} 对")
    
    if len(mapping_pairs) > 0:
        identical_ratio = identical_count / len(mapping_pairs) * 100
        similar_ratio = (identical_count + similar_count) / len(mapping_pairs) * 100
        print(f"- 完全相同比例: {identical_ratio:.1f}%")
        print(f"- 高度相似比例: {similar_ratio:.1f}%")
        
        # 显示详细信息
        if identical_count > 0:
            print(f"\n完全相同参数示例:")
            identical_pairs = [(k1, k2) for k1, k2 in mapping_pairs if torch.equal(
                safe_open(model_dir / weight_map[k1], framework="pt").get_tensor(k1),
                safe_open(model_dir / weight_map[k2], framework="pt").get_tensor(k2)
            )][:3]
            for k1, k2 in identical_pairs:
                print(f"  - {k1} == {k2}")
        
        if different_count > 0:
            print(f"\n不同参数示例:")
            different_pairs = [(k1, k2) for k1, k2 in mapping_pairs if not torch.equal(
                safe_open(model_dir / weight_map[k1], framework="pt").get_tensor(k1),
                safe_open(model_dir / weight_map[k2], framework="pt").get_tensor(k2)
            )][:3]
            for k1, k2 in different_pairs:
                print(f"  - {k1} != {k2}")

def compare_visual_and_map_encoder_across_models(
    model_a_dir,
    model_b_dir,
):
    """
    对比两个模型中 visual 和 map_encoder 参数是否完全相同。
    model_a 中的 model.map_encoder.* 与 model_b 中的 model.map_encoder.* 对比；
    model_a 中的 visual.* 与 model_b 中的 visual.* 对比。
    """
    try:
        from safetensors import safe_open
        import torch
        from tqdm import tqdm
    except ImportError:
        print("警告：需要安装safetensors、torch和tqdm库")
        print("请运行: pip install safetensors torch tqdm")
        return

    model_a_dir = Path(model_a_dir)
    model_b_dir = Path(model_b_dir)

    def load_weight_map(model_dir):
        index_file = model_dir / "model.safetensors.index.json"
        if not index_file.exists():
            raise FileNotFoundError(f"索引文件不存在: {index_file}")
        with open(index_file, "r", encoding="utf-8") as f:
            return json.load(f).get("weight_map", {})

    print("\n" + "=" * 80)
    print(f"跨模型对比 visual 和 map_encoder 参数")
    print(f"  模型A: {model_a_dir}")
    print(f"  模型B: {model_b_dir}")
    print("=" * 80)

    weight_map_a = load_weight_map(model_a_dir)
    weight_map_b = load_weight_map(model_b_dir)

    def compare_group(prefix_label, key_prefix_a, key_prefix_b):
        keys_a = sorted(k for k in weight_map_a if k.startswith(key_prefix_a))
        keys_b = sorted(k for k in weight_map_b if k.startswith(key_prefix_b))

        print(f"\n--- {prefix_label} ---")
        print(f"  模型A 参数数量: {len(keys_a)}")
        print(f"  模型B 参数数量: {len(keys_b)}")

        # 建立对应关系：将 key_prefix_a 替换为 key_prefix_b 后查找
        pairs = []
        only_in_a = []
        only_in_b_set = set(keys_b)
        for ka in keys_a:
            kb = ka.replace(key_prefix_a, key_prefix_b, 1)
            if kb in only_in_b_set:
                pairs.append((ka, kb))
                only_in_b_set.discard(kb)
            else:
                only_in_a.append(ka)
        only_in_b = list(only_in_b_set)

        print(f"  匹配参数对数量: {len(pairs)}")
        if only_in_a:
            print(f"  仅在模型A中存在 ({len(only_in_a)} 个): {only_in_a[:5]}{'...' if len(only_in_a) > 5 else ''}")
        if only_in_b:
            print(f"  仅在模型B中存在 ({len(only_in_b)} 个): {only_in_b[:5]}{'...' if len(only_in_b) > 5 else ''}")

        if not pairs:
            print("  未找到匹配参数对，跳过比较")
            return

        identical_count = 0
        different_count = 0
        shape_mismatch_count = 0
        different_examples = []

        # 按文件对分组，减少文件打开次数
        file_to_pairs = {}
        for ka, kb in pairs:
            fa = weight_map_a[ka]
            fb = weight_map_b[kb]
            file_key = (fa, fb)
            file_to_pairs.setdefault(file_key, []).append((ka, kb))

        for (fa, fb), pair_list in file_to_pairs.items():
            path_a = model_a_dir / fa
            path_b = model_b_dir / fb
            if not path_a.exists() or not path_b.exists():
                print(f"  警告：权重文件不存在: {path_a} 或 {path_b}")
                different_count += len(pair_list)
                continue
            try:
                with safe_open(path_a, framework="pt") as f_a, \
                     safe_open(path_b, framework="pt") as f_b:
                    for ka, kb in tqdm(pair_list, desc=f"  比较 {fa[:40]}", leave=False):
                        try:
                            ta = f_a.get_tensor(ka)
                            tb = f_b.get_tensor(kb)
                            if ta.dtype == torch.bfloat16:
                                ta = ta.float()
                            if tb.dtype == torch.bfloat16:
                                tb = tb.float()
                            if ta.shape != tb.shape:
                                shape_mismatch_count += 1
                                different_examples.append(
                                    f"形状不同: {ka} {ta.shape} vs {tb.shape}"
                                )
                                continue
                            if torch.equal(ta, tb):
                                identical_count += 1
                            else:
                                different_count += 1
                                max_diff = (ta - tb).abs().max().item()
                                if len(different_examples) < 5:
                                    different_examples.append(
                                        f"值不同: {ka}  max_diff={max_diff:.6f}"
                                    )
                        except Exception as e:
                            print(f"\n  错误：比较 {ka} 失败: {e}")
                            different_count += 1
            except Exception as e:
                print(f"\n  错误：加载权重文件失败: {e}")
                different_count += len(pair_list)

        total = len(pairs)
        print(f"\n  比较结果:")
        print(f"    完全相同: {identical_count} / {total}  ({identical_count/total*100:.1f}%)")
        print(f"    值不同:   {different_count} / {total}  ({different_count/total*100:.1f}%)")
        if shape_mismatch_count:
            print(f"    形状不同: {shape_mismatch_count} / {total}")
        if different_examples:
            print(f"  不同参数示例 (最多5个):")
            for ex in different_examples:
                print(f"    - {ex}")
        if identical_count == total:
            print("  ✅ 所有匹配参数完全相同！")
        else:
            print("  ❌ 存在不同的参数。")

    # 对比 visual 部分
    compare_group(
        prefix_label="visual 参数对比",
        key_prefix_a="visual",
        key_prefix_b="visual",
    )

    # 对比 map_encoder 部分
    compare_group(
        prefix_label="model.map_encoder 参数对比",
        key_prefix_a="model.map_encoder",
        key_prefix_b="model.map_encoder",
    )


def analyze_model_structure():
    """分析模型结构，统计map_encoder相关的key数量"""
    
    # 模型目录路径
    # model_dir = Path("/apdcephfs_wzj/share_304937439/huxley/codebase/llama_factory_with_map_encoder/saves/STEP/qwen2_5vl-7b/full/STEP_sft_qwen2_5vl_bs128_crop_560_Ahead_two_tower/checkpoint-500")
    model_dir = Path("/apdcephfs_wzj/share_304937439/huxley/codebase/llama_factory_with_map_encoder/saves/STEP/qwen2_5vl-7b/full/debug_two_tower/checkpoint-44")
    # 读取模型索引文件
    index_file = model_dir / "model.safetensors.index.json"
    
    if not index_file.exists():
        print(f"错误：模型索引文件不存在: {index_file}")
        return
    
    print(f"正在分析模型结构: {model_dir.name}")
    print("=" * 80)
    
    # 读取索引文件
    with open(index_file, 'r', encoding='utf-8') as f:
        index_data = json.load(f)
    
    # 获取权重映射
    weight_map = index_data.get("weight_map", {})
    
    print(f"模型总参数数量: {index_data.get('metadata', {}).get('total_parameters', '未知')}")
    print(f"模型总大小: {index_data.get('metadata', {}).get('total_size', '未知')} bytes")
    print(f"权重参数总数: {len(weight_map)}")
    print()
    
    # 统计model.map_encoder相关的key
    map_encoder_keys = []
    for key in weight_map.keys():
        if key.startswith("model.map_encoder"):
            map_encoder_keys.append(key)
    
    print(f"model.map_encoder下面的key数量: {len(map_encoder_keys)}")
    print("=" * 80)
    
    # 按层级组织显示map_encoder的结构
    if map_encoder_keys:
        print("model.map_encoder结构分析:")
        print("-" * 80)
        
        # 按层级组织
        structure = {}
        for key in map_encoder_keys:
            parts = key.split(".")
            current = structure
            for part in parts[2:]:  # 跳过"model.map_encoder"
                if part not in current:
                    current[part] = {}
                current = current[part]
        
        def print_structure(node, prefix="", level=0):
            for key, value in node.items():
                if level == 0:
                    print(f"  {key}")
                else:
                    print(f"  {'  ' * level}└── {key}")
                if value:
                    print_structure(value, prefix, level + 1)
        
        print_structure(structure)
        print()
        
        # 显示详细的key列表
        print("详细的model.map_encoder key列表:")
        print("-" * 80)
        for i, key in enumerate(sorted(map_encoder_keys), 1):
            print(f"{i:3d}. {key}")
    
    # 统计其他主要组件
    print("\n其他主要组件统计:")
    print("-" * 80)
    
    components = {
        "model.layers": "语言模型层",
        "visual.blocks": "视觉编码器块", 
        "lm_head": "语言模型头",
        "model.embed_tokens": "词嵌入层",
        "model.norm": "语言模型归一化层"
    }
    
    for prefix, description in components.items():
        count = sum(1 for key in weight_map.keys() if key.startswith(prefix))
        print(f"{description:20s}: {count:3d} 个参数")
    
    # 统计map_encoder的blocks数量
    map_blocks = set()
    for key in map_encoder_keys:
        if "blocks." in key:
            # 提取block编号
            parts = key.split(".")
            for i, part in enumerate(parts):
                if part == "blocks" and i + 1 < len(parts):
                    block_num = parts[i + 1]
                    if block_num.isdigit():
                        map_blocks.add(int(block_num))
    
    if map_blocks:
        print(f"\nmodel.map_encoder包含 {len(map_blocks)} 个blocks")
        print(f"block编号范围: {min(map_blocks)} - {max(map_blocks)}")
    
    # 检查map_encoder权重中只包含0或1的参数
    if map_encoder_keys:
        analyze_map_encoder_binary_weights(model_dir, map_encoder_keys, weight_map)
    
    # 比较language_model.map_encoder和visual部分的权重
    compare_map_encoder_and_visual_weights(model_dir, weight_map)

if __name__ == "__main__":
    analyze_model_structure()

    # 对比 checkpoint-44 与基础模型的 visual 和 map_encoder 参数
    compare_visual_and_map_encoder_across_models(
        model_a_dir="/apdcephfs_wzj/share_304937439/huxley/codebase/llama_factory_with_map_encoder/saves/STEP/qwen2_5vl-7b/full/debug_two_tower",
        model_b_dir="/apdcephfs_wzj/share_304937439/huxley/codebase/models/Qwen/Qwen2.5-VL-7B-with-map-encoder",
    )