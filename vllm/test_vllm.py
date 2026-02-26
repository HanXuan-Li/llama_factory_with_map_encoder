import requests
import base64
import json
import time
from io import BytesIO
from PIL import Image

# --- 配置区域 ---
# 请确保这里的端口和你 vLLM 启动的端口一致
API_URL = "http://localhost:8081/v1/chat/completions"

# 必须和你启动命令里的 --served-model-name 完全一致
MODEL_NAME = "qwen2_sft_v1" 

def create_dummy_image():
    """创建一个 100x100 的红色测试图片"""
    print("🎨 正在生成测试图片...")
    return Image.new('RGB', (100, 100), color='red')

def encode_image_to_base64(image):
    """将 PIL 图片转换为 Base64 字符串"""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def test_backend():
    print(f"🚀 开始测试后端连接: {API_URL}")
    print(f"🤖 请求模型名称: {MODEL_NAME}")

    # 1. 准备数据
    try:
        img = create_dummy_image()
        img_b64 = encode_image_to_base64(img)
    except Exception as e:
        print(f"❌ 图片处理失败: {e}")
        return

    # 2. 构造 Payload (OpenAI 格式)
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is the main color of this image? Answer in one word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
                ]
            }
        ],
        "max_tokens": 20,
        "temperature": 0.1
    }
    headers = {"Content-Type": "application/json"}

    # 3. 发送请求
    start_time = time.time()
    try:
        print("⏳ 正在发送请求 (Timeout=30s)...")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        end_time = time.time()
        duration = end_time - start_time

        # 4. 分析结果
        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content']
            print(f"\n✅ **测试成功！** (耗时: {duration:.2f}s)")
            print(f"📝 模型回复: \"{content}\"")
            print("-" * 30)
            if "red" in content.lower() or "Red" in content:
                print("🎯 图像识别正确 (Detected Red)")
            else:
                print(f"⚠️ 图像识别结果可能有误: {content}")
        
        elif response.status_code == 503:
            print(f"\n⚠️ **服务过载 (503 Service Unavailable)**")
            print("原因: 显存不足或并发请求过多。")
            print("建议: 降低启动参数中的 --max-num-seqs 或 --gpu-memory-utilization。")
        
        elif response.status_code == 400:
            print(f"\n❌ **请求错误 (400 Bad Request)**")
            print(f"详细信息: {response.text}")
            print("原因: 通常是图片编码格式不对，或 prompt 格式错误。")

        else:
            print(f"\n❌ **其他错误 ({response.status_code})**")
            print(f"响应内容: {response.text}")

    except requests.exceptions.ConnectionError:
        print(f"\n❌ **连接失败**")
        print(f"无法连接到 {API_URL}")
        print("检查: 1. 服务启动了吗？ 2. 端口号(8001)对吗？ 3. 防火墙拦截？")
    except Exception as e:
        print(f"\n❌ **发生异常**: {e}")

if __name__ == "__main__":
    test_backend()