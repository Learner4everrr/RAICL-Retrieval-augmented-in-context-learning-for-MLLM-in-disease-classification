import pandas as pd
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from utility.utility import get_fullname_dict, gpt4_evaluation
import argparse
import os
import json

def load_data(args):
    df = pd.read_csv(args.input_file)
    print(df.head())
    print(df.iloc[0])
    return df

def load_model(args):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, 
        torch_dtype="auto", 
        # attn_implementation="flash_attention_2",
        device_map="auto"
    )

    processor = AutoProcessor.from_pretrained(args.model_path)
    return model, processor

def generate(args):
    df = load_data(args)
    model, processor = load_model(args)
    cancer_dict = get_fullname_dict()

    result = []
    for i in tqdm(range(len(df))):
        # if i>25:
        #     break
        # prompt = (
        #     "You are given the following EHR (Electronic Health Record) text:\n\n"
        #     "<<<\n"
        #     f"{df.iloc[i]['text']}\n"
        #     ">>>\n\n"
        #     "Based on the text alone, determine which type of disease/cancer the patient is most likely to have. "
        #     "Output only the disease/cancer name, with no additional text or explanation."
        # )

        prompt = (
            "You are given the following EHR (Electronic Health Record) text:\n\n"
            "<<<\n"
            f"{df.iloc[i]['text']}\n"
            ">>>\n\n"
            "Based on the text alone, determine the specific disease the patient is most likely to have. "
            "Please provide the full, detailed name of the disease, including any subtypes or specific classifications if available. "
            "Output only the disease name, with no additional text, explanation, or generalizations."
        )

        prompt = (
            "You are given the following EHR (Electronic Health Record) text:\n\n"
            "<<<\n"
            f"{df.iloc[i]['text']}\n"
            ">>>\n\n"
            "Based on the text alone, determine the specific cancer the patient is most likely to have. "
            "Please provide the full, detailed name of the cancer, including any subtypes or specific classifications if available. "
            "Output only the cancer name, with no additional text, explanation, or generalizations."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            }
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

        result.append(
            {
                "true_label":cancer_dict[df.iloc[i]['cancer_type']], 
                "predicted_label":output_text[0]
            }
        )

    return result


def main():
    parser = argparse.ArgumentParser(description="argparse")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--input_file", type=str, default='TCGA/text_imagepath.csv')
    parser.add_argument("--saving_path", type=str, default='only_text_spec_cancer')
    args = parser.parse_args()

    results = generate(args)

    print(results)
    saving_dir = os.path.join("./results", args.input_file.split('/')[0], args.model_path.split("/")[1], args.saving_path)
    print(saving_dir)
    os.makedirs(saving_dir, exist_ok=True)
    saving_path = os.path.join(saving_dir, "result.json")
    with open(saving_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
    
    gpt4_evaluation(saving_path)
    

if __name__ == "__main__":
    main()
# exit()
