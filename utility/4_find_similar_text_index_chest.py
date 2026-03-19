import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModel

def get_text_embedding(text, tokenizer, model, device):
    """
    给定一段文本，使用指定的 BERT 模型和分词器，
    返回文本在 BERT 最后一层 [CLS] 位的向量（或其他聚合方式）。
    """
    # 对文本进行分词并转成模型需要的输入格式
    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,      # 若文本过长，截断
        max_length=512,       # 根据实际需求设置
        padding='max_length'  # 或根据需要可用 'longest'/'do_not_pad'
    )
    # 放到指定设备（CPU/GPU）
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        # outputs.last_hidden_state 的形状一般是 [batch_size, seq_len, hidden_size]
        # 取 [CLS] 的 hidden state，一般在下标 0 位置
        last_hidden_state = outputs.last_hidden_state
        cls_embedding = last_hidden_state[:, 0, :]  # shape: [batch_size, hidden_size]

    # 返回单个向量即可（这里 batch_size=1）
    return cls_embedding.cpu().numpy().squeeze(0)

def main():
    # 1. 读取 CSV
    # csv_path = "TCGA/text_imagepath_resnet18cos.csv"        # 请修改为实际 CSV 文件路径
    # output_csv_path = "TCGA/text_imagepath_biobertcos.csv"
    # index_key = "biobertcos-v1.1"

    csv_path = "ChestXray/text_imagepath.csv"        # 请修改为实际 CSV 文件路径
    output_csv_path = csv_path
    index_key = "biobertcos"
    model_name = "dmis-lab/biobert-v1.1" #"emilyalsentzer/Bio_ClinicalBERT" #"bert-base-uncased"  "dmis-lab/biobert-v1.1"

    df = pd.read_csv(csv_path)
    # 2. 加载预训练的 BERT 模型（以 'bert-base-uncased' 为例）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)

    # 3. 提取每行文本的向量
    embeddings = []
    for idx, row in df.iterrows():
        text = str(row["text"])
        if not text.strip():
            # 如果文本为空或缺失，可以做特殊处理，这里简单地返回 None
            embeddings.append(None)
            continue

        emb = get_text_embedding(text, tokenizer, model, device)
        embeddings.append(emb)

    # 4. 计算相似度
    #    - 首先挑出有效文本（embedding 不为 None），堆叠为 [N, dim]
    valid_indices = [i for i, emb in enumerate(embeddings) if emb is not None]
    valid_embeddings = np.stack([embeddings[i] for i in valid_indices], axis=0)  # shape: [N, dim]

    # L2 归一化（可选，但通常有助于余弦相似度的计算稳定）
    norms = np.linalg.norm(valid_embeddings, axis=1, keepdims=True)
    valid_embeddings_normed = valid_embeddings / norms

    # 计算余弦相似度矩阵 (N x N)
    sim_matrix = valid_embeddings_normed @ valid_embeddings_normed.T
    # 将对角线设置为非常小值，防止匹配到自己
    np.fill_diagonal(sim_matrix, -9999.0)

    # 对每一行找相似度最大的那一行
    best_match_idx_for_valid = np.argmax(sim_matrix, axis=1)

    # 映射回原 DF 行号
    valid_to_original = {vi_idx: df_idx for vi_idx, df_idx in enumerate(valid_indices)}
    most_similar_index_list = [-1] * len(df)
    for vi_idx, bm_idx in enumerate(best_match_idx_for_valid):
        df_idx = valid_to_original[vi_idx]
        bm_df_idx = valid_to_original[bm_idx]
        most_similar_index_list[df_idx] = bm_df_idx

    # 5. 将找到的最相似文本所在行索引写入新的列
    df[index_key] = most_similar_index_list

    # 若想同时保存相似度值，可用：
    # best_match_scores_for_valid = np.max(sim_matrix, axis=1)
    # text_similarity_list = [None] * len(df)
    # for vi_idx, score in enumerate(best_match_scores_for_valid):
    #     df_idx = valid_to_original[vi_idx]
    #     text_similarity_list[df_idx] = score
    # df["text_similarity_score"] = text_similarity_list

    # 6. 保存结果到新的 CSV
    df.to_csv(output_csv_path, index=False)
    print(f"已将结果写入 {output_csv_path}")

if __name__ == "__main__":
    main()
