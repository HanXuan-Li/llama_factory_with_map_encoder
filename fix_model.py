import os
import torch
from safetensors.torch import load_file, save_file
import json

def fix_qwen2_5_vl_weights(model_dir):
    # 1. 查找目录下所有的 safetensors 文件
    files = [f for f in os.listdir(model_dir) if f.endswith(".safetensors")]
    # files = [f for f in os.listdir(model_dir) if f.endswith(".pt")]
    
    if not files:
        print(f"错误: 在 {model_dir} 未找到 .safetensors 文件")
        return

    print(f"找到 {len(files)} 个分片文件，准备开始修复...")

    for file_name in files:
        file_path = os.path.join(model_dir, file_name)
        print(f"正在处理: {file_name}...")
        
        # 加载权重
        state_dict = load_file(file_path)
        new_state_dict = {}
        changed = False

        for k, v in state_dict.items():
            # if "map_encoder" in k:
            #     import pdb; pdb.set_trace()
            # 核心逻辑：修复 map_encoder 的路径偏移
            if "model.map_encoder" in k:
                new_key = k.replace("model.map_encoder", "model.language_model.map_encoder")
                new_state_dict[new_key] = v
                changed = True
            else:
                new_state_dict[k] = v
        
        # 只有在确实发生了修改的情况下才覆盖原文件，避免无谓的磁盘开销
        if changed:
            # 备份原文件 (可选)
            os.rename(file_path, file_path + ".bak")
            save_file(new_state_dict, file_path)
            print(f"✅ 已修复并覆盖: {file_name}")
        else:
            print(f"ℹ️ 跳过: {file_name} (未发现目标 Key)")

    print("\n" + "="*30)
    print("所有权重文件修复完成！")
    print("现在你可以重新运行 LLaMA Factory 的推理或合并脚本了。")
    print("="*30)

if __name__ == "__main__":
    # 请将此处路径替换为你实际的 checkpoint 文件夹路径
    target_dir = "saves/qwen2_5vl-7b/full/sft_v1/checkpoint-10000_test/"
    fix_qwen2_5_vl_weights(target_dir)