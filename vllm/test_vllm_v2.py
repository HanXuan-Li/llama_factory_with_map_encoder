import requests
import base64
import json
import time
from io import BytesIO
from PIL import Image

# --- 配置区域 ---
API_URL = "http://localhost:8081/v1/chat/completions"
MODEL_NAME = "qwen2_sft_v1"

# 你的测试数据文件路径
DATA_FILE = "/data/lhx/llama_factory_with_map_encoder/data/map_train_data_v1/inst_answer_modified.jsonl"


def load_first_sample(filepath):
    """从 JSONL 文件读取第n条数据"""
    with open(filepath, "r", encoding="utf-8") as f:
        for _ in range(1):
            f.readline()  # 跳过第1、2条
        line = f.readline().strip()
    sample = json.loads(line)
    print("📦 原始数据字段:", list(sample.keys()))
    return sample


def encode_image_to_base64(image_path):
    """从文件路径读取图片并转为 Base64"""
    with Image.open(image_path) as img:
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")


def build_payload(sample):
    """
    将 ShareGPT 格式的 sample 转换为 OpenAI chat/completions payload。
    支持 messages 中 <image> 占位符替换为实际图片。
    """
    messages = sample.get("messages", [])
    image_paths = sample.get("images", [])  # 如果是路径列表
    # maps = sample.get("maps", [])  # 暂时忽略 maps

    # 预先编码所有图片
    encoded_images = []
    for path in image_paths:
        print(f"🖼️  加载图片: {path}")
        try:
            b64 = encode_image_to_base64(path)
            encoded_images.append(b64)
        except Exception as e:
            print(f"  ⚠️ 图片加载失败: {e}")
            encoded_images.append(None)

    image_index = 0
    openai_messages = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        # 检查 content 中是否含有 <image> 占位符
        # ShareGPT 格式通常用 <image> 标记图片插入位置
        if "<image>" in content and encoded_images:
            # 将文本按 <image> 分割，逐段构造多模态 content
            parts = content.split("<image>")
            content_blocks = []
            for i, text_part in enumerate(parts):
                if text_part.strip():
                    content_blocks.append({"type": "text", "text": text_part})
                # 在每个分隔符位置插入对应图片
                if i < len(parts) - 1:
                    if image_index < len(encoded_images) and encoded_images[image_index]:
                        b64 = encoded_images[image_index]
                        content_blocks.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}
                        })
                    image_index += 1
            openai_messages.append({"role": role, "content": content_blocks})
        else:
            # 纯文本消息
            openai_messages.append({"role": role, "content": content})

    return {
        "model": MODEL_NAME,
        "messages": openai_messages,
        "max_tokens": 512,
        "temperature": 0.1
    }


def test_with_real_data():
    print(f"🚀 开始测试后端: {API_URL}")
    print(f"📂 数据文件: {DATA_FILE}\n")

    # 1. 加载第一条数据
    try:
        sample = load_first_sample(DATA_FILE)
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    # 打印原始消息，便于 debug
    print("\n📋 原始 messages:")
    for msg in sample.get("messages", []):
        role = msg.get("role")
        content = msg.get("content", "")
        preview = content[:200].replace("\n", " ")
        print(f"  [{role}]: {preview}{'...' if len(content) > 200 else ''}")
    print(f"\n🖼️  图片列表: {sample.get('images', [])}")
    print(f"🗺️  地图列表: {sample.get('maps', [])} (当前已跳过)\n")

    # 2. 构造 payload
    try:
        payload = build_payload(sample)
    except Exception as e:
        print(f"❌ Payload 构造失败: {e}")
        return

    headers = {"Content-Type": "application/json"}

    # 3. 发送请求
    start_time = time.time()
    try:
        print("⏳ 正在发送请求 (Timeout=60s)...")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        duration = time.time() - start_time

        if response.status_code == 200:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            print(f"\n✅ 测试成功！(耗时: {duration:.2f}s)")
            print(f"📝 模型回复:\n{content}")

        elif response.status_code == 503:
            print(f"\n⚠️ 503 Service Unavailable — 显存不足或并发过高")
            print("建议降低 --max-num-seqs 或 --gpu-memory-utilization")

        elif response.status_code == 400:
            print(f"\n❌ 400 Bad Request")
            print(f"详细: {response.text}")

        else:
            print(f"\n❌ 错误 {response.status_code}: {response.text}")

    except requests.exceptions.ConnectionError:
        print(f"\n❌ 连接失败，无法连接到 {API_URL}")
        print("请检查: 服务是否启动 / 端口是否正确 / 防火墙设置")
    except Exception as e:
        print(f"\n❌ 异常: {e}")


if __name__ == "__main__":
    test_with_real_data()