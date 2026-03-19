from openai import OpenAI
import os
import time
import numpy as np
import pandas as pd
import json
from tqdm import tqdm

def get_fullname_dict():
    cancer_dict = {
        "BRCA": "Breast Invasive Carcinoma",
        "UCEC": "Uterine Corpus Endometrial Carcinoma",
        "LGG": "Brain Lower Grade Glioma",
        "LUAD": "Lung Adenocarcinoma",
        "BLCA": "Bladder Urothelial Carcinoma"
    }
    return cancer_dict


def cal_metrics(true_label, predict_label, file_path):

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    # 计算各项指标
    acc = accuracy_score(true_label, predict_label)

    macro_p = precision_score(true_label, predict_label, average='macro')
    macro_r = recall_score(true_label, predict_label, average='macro')
    macro_f1 = f1_score(true_label, predict_label, average='macro')

    micro_p = precision_score(true_label, predict_label, average='micro')
    micro_r = recall_score(true_label, predict_label, average='micro')
    micro_f1 = f1_score(true_label, predict_label, average='micro')

    print("Accuracy        = {:.4f}".format(acc))
    print("Micro Precision = {:.4f}".format(micro_p))
    print("Micro Recall    = {:.4f}".format(micro_r))
    print("Micro F1        = {:.4f}".format(micro_f1))
    print("Macro Precision = {:.4f}".format(macro_p))
    print("Macro Recall    = {:.4f}".format(macro_r))
    print("Macro F1        = {:.4f}".format(macro_f1))

    # 将指标保存到字典中
    metrics = {
        "Accuracy": acc,
        "Micro Precision": micro_p,
        "Micro Recall": micro_r,
        "Micro F1": micro_f1,
        "Macro Precision": macro_p,
        "Macro Recall": macro_r,
        "Macro F1": macro_f1
    }

    with open(file_path, "a", encoding="utf-8") as f:
        f.write(f"Accuracy        = {acc:.4f}\n")
        f.write(f"Micro Precision = {micro_p:.4f}\n")
        f.write(f"Micro Recall    = {micro_r:.4f}\n")
        f.write(f"Micro F1        = {micro_f1:.4f}\n")
        f.write(f"Macro Precision = {macro_p:.4f}\n")
        f.write(f"Macro Recall    = {macro_r:.4f}\n")
        f.write(f"Macro F1        = {macro_f1:.4f}\n\n")  # 末尾多加一个空行分隔

    # with open(file_path, 'a') as f:
    #     json.dump(metrics, f, indent=4)
    #     f.write('\n\n')


def exact_match_evaluation(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    true_label_temp = [d['true_label'].strip().lower() for d in data]
    predicted_label_temp = [d['predicted_label'].strip().lower() for d in data]

    cal_metrics(true_label_temp, predicted_label_temp, os.path.join(os.path.dirname(path), 'exact_match_metrics.txt'))


def gpt4_evaluation(path):
    with open("/users/8/zhan8023/gpt4api.txt", "r", encoding="utf-8") as f:
        api_key = f.read()
    client = OpenAI(api_key = api_key.strip())

    def prompt_gpt4(prompt):
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="gpt-4o-mini",
        )
        return chat_completion.choices[0].message.content


    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    true_label_temp = []
    predicted_label_temp = []

    for d in tqdm(data):
        prompt = (
            f"True label: {d['true_label']}\n"
            f"Predicted label: {d['predicted_label']}\n"
            "If the predicted label semantically matches the true label, return 1. Otherwise, return 0. Only return 1 or 0."
        ) # or if the predicted label is a broader category of the true label, 

        res = prompt_gpt4(prompt)
        # print(res)
        true_label_temp.append(d['true_label'])
        predicted_label_temp.append(d['predicted_label'])
        if res == "1":
            predicted_label_temp[-1] = d['true_label']
        d['gpt'] = res

    
    cal_metrics(true_label_temp, predicted_label_temp, os.path.join(os.path.dirname(path), 'metrics.txt'))

    with open(os.path.join(os.path.dirname(path), 'result_gpt.txt'), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)


    