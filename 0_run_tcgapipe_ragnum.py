import pandas as pd
from tqdm import tqdm
from transformers import pipeline, Gemma3ForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from utility.utility import get_fullname_dict, gpt4_evaluation, exact_match_evaluation
from utility.prompt import get_prompt
import argparse
import os
import json
import torch
import subprocess

def pre(args):
    if "gemma" in args.model_path:
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

def load_data(args):
    df = pd.read_csv(args.input_file)
    print(df.head())
    print(df.iloc[0])
    return df

def load_model(args):
    model = Gemma3ForConditionalGeneration.from_pretrained(
        args.model_path, device_map="auto"
    ).eval()

    processor = AutoProcessor.from_pretrained(args.model_path)
    return model, processor

def load_pipe(args):
    return pipeline(
        "image-text-to-text", #"image-text-to-text", # text2text-generation
        model=args.model_path,
        device_map="auto", 
        torch_dtype=torch.bfloat16
    )

def generate(args):
    df = load_data(args)
    # model, processor = load_model(args)
    pipe = load_pipe(args)
    cancer_dict = get_fullname_dict()

    result = []
    for i in tqdm(range(len(df))):
        # if i>5:
        #     break
        temp_rag = []
        for idx in json.loads(df.iloc[i][args.key_index]):
            # print(idx)
            temp_rag.append(df.iloc[idx])
        temp_rag = temp_rag[:args.rag_num][::-1]

        messages = get_prompt(args.exp_type, df.iloc[i], temp_rag)

        try:
            output_text = pipe(text=messages, max_new_tokens=200)[0]['generated_text'][-1]['content']
            # print(json.dumps(output_text, indent=4, ensure_ascii=False))
            # print("-"*30)
            # print(output_text[0]['generated_text'][-1]['content'])
            # print("-"*30)

            result.append(
                {
                    "true_label":df.iloc[i]['cancer_type'], 
                    "predicted_label":output_text
                }
            )
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            messages = get_prompt(args.exp_type, df.iloc[i], temp_rag[-1])
            output_text = pipe(text=messages, max_new_tokens=200)[0]['generated_text'][-1]['content']
            result.append(
                {
                    "true_label":df.iloc[i]['cancer_type'], 
                    "predicted_label":output_text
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
                "image_text_rag",
                "image_text_rag_num"], 
        help="exp_type"
    )
    parser.add_argument("--key_index", type=str, default='img_cos')  # img_cos,textbertcos,resnet101cos,biobertcos,resnet18cos,biobertcos-v1.1
    parser.add_argument("--rag_num", type=int, default=1)
    args = parser.parse_args()
    print(args)
    pre(args)


    results = generate(args)
    # print(results)
    if "num" in args.exp_type:
        saving_dir = os.path.join("./results", args.input_file.split('/')[0], args.model_path.split("/")[1], "0_"+args.exp_type, args.key_index, str(args.rag_num))
    elif "rag" in args.exp_type:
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