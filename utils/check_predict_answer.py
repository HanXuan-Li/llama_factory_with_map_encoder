import json
import os
import cv2
import re
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# 注意：在多进程模式下，子进程必须能找到被调用的函数
from vis_position.vis_position import find_and_mark_prediction_and_answer

# --- 配置路径 ---
# predict_path = "/data/lhx/My_LLaMA_Factory/LlamaFactory/saves/qwen2_5vl-7b-baseline/full/sft/checkpoint-10000/inference_results/generated_predictions.jsonl"
predict_path = "/data/lhx/llama_factory_with_map_encoder/saves/qwen2_5vl-7b/full/sft_v1/checkpoint-10000/inference_results/generated_predictions.jsonl"

# data_path = "/data/lhx/llama_factory_with_map_encoder/data/map_train_data_v1/inst_answer_modified_baseline.jsonl"
data_path = "/data/lhx/llama_factory_with_map_encoder/data/map_train_data_v1/inst_answer_modified.jsonl"

# output_dir = "/data/lhx/llama_factory_with_map_encoder/utils/vis_position/output_260124_baseline/"
output_dir = "/data/lhx/llama_factory_with_map_encoder/utils/vis_position/output_260125_ckp10000"

os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------------

def extract_answer(text):
    if not text:
        return ""
    pattern = r'<answer>(.*?)</answer>'
    matches = re.findall(pattern, text, re.DOTALL)
    return matches[0].strip() if matches else text.strip()

def process_single_item(args):
    """
    单条数据处理函数，供进程池调用。
    args 为元组，包含处理所需的所有信息。
    """
    idx, item, predicted_raw, output_dir = args
    
    try:
        answer_raw = item["messages"][2]["content"]
        image_path = item["images"][0]

        ext_pred = extract_answer(predicted_raw)
        ext_gt = extract_answer(answer_raw)

        # 执行核心可视化函数
        result = find_and_mark_prediction_and_answer(ext_pred, ext_gt, image_path)
        
        if not isinstance(result, tuple):
            return {"status": "skipped", "reason": str(result)}

        marked_image, is_correct = result
        status_label = "HIT" if is_correct else "MISS"

        # 保存图片
        if marked_image is not None:
            file_base = os.path.basename(image_path).split(".")[0]
            safe_pred = re.sub(r'[\\/:*?"<>|]', '_', ext_pred)[:20]
            save_name = f"{idx:04d}_{status_label}_{file_base}_{safe_pred}.png"
            output_image_path = os.path.join(output_dir, save_name)
            cv2.imwrite(output_image_path, marked_image)

        # 返回单条处理结果供主进程统计
        return {
            "status": "success",
            "is_correct": is_correct,
            "log": {
                "index": idx,
                "image": image_path,
                "gt": ext_gt,
                "pred": ext_pred,
                "status": status_label
            }
        }
    except Exception as e:
        return {"status": "error", "reason": str(e), "index": idx}

# --------------------------------------------------------------------------------
# 主程序
# --------------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. 加载数据
    with open(predict_path, "r", encoding="utf-8") as f:
        predicted_data = [json.loads(line) for line in f if line.strip()]
    with open(data_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]

    total_items = min(len(data), len(predicted_data))
    print(f"🚀 开始并行处理数据，总计: {total_items} 条，使用 CPU 核心数: {os.cpu_count()}")

    # 2. 准备并行任务参数
    task_args = []
    for idx in range(total_items):
        task_args.append((idx, data[idx], predicted_data[idx]["predict"], output_dir))

    # 3. 统计初始化
    metrics = {"total": 0, "correct": 0, "wrong": 0, "skipped": 0}
    detailed_results = []

    # 4. 进程池执行
    # max_workers 建议设置为 CPU 核心数，或稍微留几个余量
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [executor.submit(process_single_item, arg) for arg in task_args]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            res = future.result()
            
            if res["status"] == "success":
                metrics["total"] += 1
                if res["is_correct"]:
                    metrics["correct"] += 1
                else:
                    metrics["wrong"] += 1
                detailed_results.append(res["log"])
            else:
                metrics["skipped"] += 1
                # print(f"\n[Error/Skipped] Index {res.get('index')}: {res.get('reason')}")

    # 5. 生成报告逻辑 (保持不变)
    accuracy = (metrics["correct"] / metrics["total"] * 100) if metrics["total"] > 0 else 0
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_content = f"""
========================================
           测试评估报告 (并行版)
========================================
测试时间:     {current_time}
预测文件:     {os.path.basename(predict_path)}
数据文件:     {os.path.basename(data_path)}
----------------------------------------
总处理样本数:  {metrics['total']}
预测正确 (HIT): {metrics['correct']}
预测错误 (MISS): {metrics['wrong']}
跳过/失败数:    {metrics['skipped']}
----------------------------------------
最终准确率:     {accuracy:.2f}%
========================================
"""
    print(report_content)

    # 保存文件
    with open(os.path.join(output_dir, "evaluation_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_content)
    with open(os.path.join(output_dir, "detailed_log.json"), "w", encoding="utf-8") as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=4)

    print(f"✅ 处理完成！报告已保存至 {output_dir}")