import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
import torchxrayvision as xrv

# def get_image_embedding(image_path, model, transform, device):
#     """
#     给定图片路径，使用指定的模型和预处理，
#     返回图片在最后一层的特征向量（embedding）。
#     """
#     # 打开图片并转换为 RGB
#     image = Image.open(image_path).convert('RGB')
#     # 预处理
#     image = transform(image).unsqueeze(0).to(device)

#     with torch.no_grad():
#         embedding = model(image)  # shape: [1, embedding_dim]

#     return embedding.cpu().numpy().squeeze()  # 转为 numpy 数组并去掉 batch 维度

def get_image_embedding(image_path, model, transform, device):
    """
    给定图片路径，使用指定的模型和预处理，
    返回图片在最后一层的特征向量（embedding）。
    """
    # 打开图片并转换为 grayscale for chest X-ray model
    image = Image.open(image_path).convert('L')  # Convert to grayscale
    # 预处理
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        # Extract features from the features part of the model, not the full forward pass
        features = model.features(image)  # Use features extractor
        # Global average pooling
        embedding = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        embedding = embedding.view(embedding.size(0), -1)  # Flatten

    return embedding.cpu().numpy().squeeze()  # 转为 numpy 数组并去掉 batch 维度

def main():
    # 1. 读取 CSV 文件
    csv_path = "ChestXray/text_imagepath.csv"         # 请修改为实际的 CSV 文件路径
    output_csv_path = csv_path 
    index_key = "densenet121cos_list"
    df = pd.read_csv(csv_path)

    # 2. 准备预训练模型（以 ResNet50 为例），并去掉最终全连接层
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load the pre-trained CXR model from torchxrayvision
    resnet = xrv.models.get_model("densenet121-res224-rsna")
    # Don't modify the classifier, we'll extract features from the features layer instead
    resnet.eval()
    resnet.to(device)

    # 3. 定义图片预处理 - Modified for chest X-ray model
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        # Use chest X-ray specific normalization (or remove normalization)
        # The torchxrayvision models typically expect values in [0, 1] range
    ])

    # 4. 对所有图片进行特征提取
    embeddings = []
    for idx, row in df.iterrows():
        image_path = 'ChestXray/'+row["image_path"]
        if not os.path.exists(image_path):
            print(f"Warning: {image_path} 不存在，跳过此行。")
            embeddings.append(None)
            continue
        emb = get_image_embedding(image_path, resnet, transform, device)
        embeddings.append(emb)
    
    # 5. 计算每张图片与其他图片的相似度
    #    - 首先将 embeddings 拼成一个 2D 数组，然后做余弦相似度
    #    - 要确保只在非空（未读取到图片/异常）的行中做计算，若有异常情况需自行处理

    # 找到正常提取了 embedding 的索引
    valid_indices = [i for i, emb in enumerate(embeddings) if emb is not None]
    # 只对有效 embedding 做堆叠
    valid_embeddings = np.stack([embeddings[i] for i in valid_indices], axis=0)
    
    # 对向量进行 L2 归一化
    norm = np.linalg.norm(valid_embeddings, axis=1, keepdims=True)
    valid_embeddings_normed = valid_embeddings / norm

    # 计算相似度矩阵 (N x N)
    sim_matrix = valid_embeddings_normed @ valid_embeddings_normed.T  # 点乘得到余弦相似度

    # 对角线先设为极小值，这样就不会匹配到自己
    np.fill_diagonal(sim_matrix, -9999.0)

    # 找出每行最相似的前20个索引
    top_k_indices = np.argsort(sim_matrix, axis=1)[:, :-21:-1]

    # 将最相似的索引写入列表中
    most_similar_index_list = [[] for _ in range(len(df))]
    for i, indices in enumerate(top_k_indices):
        df_idx = valid_indices[i]
        for idx in indices:
            most_similar_index_list[df_idx].append(valid_indices[idx])

    # 6. 将找到的最相似图片所在行的索引列表写入新列
    df[index_key] = most_similar_index_list

    # 7. 保存结果到新的 CSV
    df.to_csv(output_csv_path, index=False)
    print(f"已将结果写入 {output_csv_path}")

if __name__ == "__main__":
    main()
