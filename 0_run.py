import pandas as pd
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from utility.utility import get_fullname_dict, gpt4_evaluation, exact_match_evaluation
from utility.prompt import get_prompt
import argparse
import os
import json
import torch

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

        messages = get_prompt(args.exp_type, df.iloc[i], df.iloc[df.iloc[i][args.key_index]])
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
                "true_label":df.iloc[i]['cancer_type'], 
                "predicted_label":output_text[0]
            }
        )

    return result


def main():
    parser = argparse.ArgumentParser(description="argparse")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--input_file", type=str, default='TCGA/text_imagepath.csv')
    parser.add_argument(
        "--exp_type",
        type=str,
        default="image_only",
        choices=["image_only", 
                "text_only",  
                "image_text",
                "image_rag",
                "text_rag",
                "image_text_rag"], 
        help="exp_type"
    )
    parser.add_argument("--key_index", type=str, default='img_cos')  # img_cos,textbertcos,resnet101cos,biobertcos,resnet18cos,biobertcos-v1.1
    
    args = parser.parse_args()
    print(args)


    results = generate(args)
    # print(results)

    if "rag" in args.exp_type:
        saving_dir = os.path.join("./results", args.input_file.split('/')[0], args.model_path.split("/")[1], args.exp_type+'_'+args.key_index)
    else:
        saving_dir = os.path.join("./results", args.input_file.split('/')[0], args.model_path.split("/")[1], args.exp_type)

    print(saving_dir)
    os.makedirs(saving_dir, exist_ok=True)
    saving_path = os.path.join(saving_dir, "result.json")
    with open(saving_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
    
    # gpt4_evaluation(saving_path)
    exact_match_evaluation(saving_path)
    

if __name__ == "__main__":
    main()