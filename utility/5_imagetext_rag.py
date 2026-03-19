import pandas as pd
from tqdm import tqdm

df = pd.read_csv('TCGA/text_imagepath_biobertcos.csv')
# index_key = 'img_cos'
# index_key = 'textbertcos'
# index_key = "resnet101cos"
# index_key = "biobertcos"
# index_key = "resnet18cos"
index_key = "biobertcos-v1.1"

print(df.head())

print(df.iloc[0])

# exit()

from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

# default: Load the model on the available device(s)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct", 
    torch_dtype="auto", 
    # attn_implementation="flash_attention_2",
    device_map="auto"
)


# default processer
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")


true_label = []
predict_label = []
for i in tqdm(range(len(df))):

    example_prompt = (
        "You are given the following EHR (Electronic Health Record) text with a medical image that includes a tumor sample:\n\n"
        "<<<"
        f"{df.iloc[df.iloc[i][index_key]]['text']}\n\n"
        ">>>\n\n"
        "The possible cancer types are:\n"
        "- BRCA\n"
        "- UCEC\n"
        "- LGG\n"
        "- LUAD\n"
        "- BLCA\n\n"
        "Based on the EHR text and image, choose the single cancer type that best fits. "
        "Output only the cancer name, with no additional text or explanation."
    )

    prompt = (
        "You are given the following EHR (Electronic Health Record) text with a medical image that includes a tumor sample:\n\n"
        "<<<"
        f"{df.iloc[i]['text']}\n\n"
        ">>>\n\n"
        "The possible cancer types are:\n"
        "- BRCA\n"
        "- UCEC\n"
        "- LGG\n"
        "- LUAD\n"
        "- BLCA\n\n"
        "Based on the EHR text and image, choose the single cancer type that best fits. "
        "Output only the cancer name, with no additional text or explanation."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+df.iloc[df.iloc[i][index_key]]['image_path'],
                },
                {"type": "text", "text": example_prompt},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": df.iloc[df.iloc[i][index_key]]['cancer_type']}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+df.iloc[i]['image_path'],
                },
                {"type": "text", "text": prompt},
            ],
        },
    ]

    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    # print(output_text)

    true_label.append(df.iloc[i]['cancer_type'])
    predict_label.append(output_text[0])


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 计算各项指标
acc = accuracy_score(true_label, predict_label)

macro_p = precision_score(true_label, predict_label, average='macro')
macro_r = recall_score(true_label, predict_label, average='macro')
macro_f1 = f1_score(true_label, predict_label, average='macro')

micro_p = precision_score(true_label, predict_label, average='micro')
micro_r = recall_score(true_label, predict_label, average='micro')
micro_f1 = f1_score(true_label, predict_label, average='micro')

print("Accuracy = {:.4f}".format(acc))
print("Micro Precision = {:.4f}".format(micro_p))
print("Micro Recall    = {:.4f}".format(micro_r))
print("Micro F1        = {:.4f}".format(micro_f1))
print("Macro Precision = {:.4f}".format(macro_p))
print("Macro Recall    = {:.4f}".format(macro_r))
print("Macro F1        = {:.4f}".format(macro_f1))

