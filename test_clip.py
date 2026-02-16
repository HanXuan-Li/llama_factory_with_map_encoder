import torch
from transformers import CLIPProcessor, CLIPModel

device = "cuda" if torch.cuda.is_available() else "cpu"

def encode_word_list(word_list):
    # 1. 初始化模型和处理器 (使用 Base 版本的 ViT)
    model_id = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)

    print(f"输入单词列表: {word_list}")

    # 2. 批量预处理
    # padding=True 会自动处理不同长度的单词，将其补齐到相同长度的 Tensor
    inputs = processor(text=word_list, return_tensors="pt", padding=True).to(device)

    # 3. 提取特征向量
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)

    # 4. 归一化 (L2 Normalization)
    # 这一步对于计算语义相似度至关重要
    text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    import pdb; pdb.set_trace()
    return text_features

if __name__ == "__main__":
    # 生成五个单词的 list
    my_words = ['Agent', 'Explore', 'Garbage Can', 'Obstacle', 'Unexplore']
    
    # 获取编码后的特征
    features = encode_word_list(my_words)

    # 结果展示
    print("-" * 50)
    print(f"特征矩阵形状 (Shape): {features.shape}") 
    # 预期输出: torch.Size([5, 512]) -> 5个单词，每个单词是512维向量
    
    for i, word in enumerate(my_words):
        # 打印每个单词的前 3 个特征维度作为参考
        print(f"单词 '{word}' 的部分特征: {features[i][:3].tolist()}...")
    print("-" * 50)