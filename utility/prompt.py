prompt_image = (
        "You are provided with a medical image. "
        "The possible cancer types are:\n"
        "- BRCA\n"
        "- UCEC\n"
        "- LGG\n"
        "- LUAD\n"
        "- BLCA\n\n"
        "Identify the cancer type shown in the image. "
        "Only output one of the five options above as your answer, "
        "with no additional text or explanation."
    )

prompt_text = (
        "You are given the following EHR (Electronic Health Record) text:\n\n"
        "<<<\n"
        "{text}\n"
        ">>>\n\n"
        "The possible cancer types are:\n"
        "- BRCA\n"
        "- UCEC\n"
        "- LGG\n"
        "- LUAD\n"
        "- BLCA\n\n"
        "Based on the EHR text, choose the single cancer type that best fits. "
        "Output only the cancer name, with no additional text or explanation."
    )

prompt_both = (
    "You are given the following EHR (Electronic Health Record) text with a medical image. \n\n"
    "<<<\n"
    "{text}\n"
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




prompt_both = """You are given the following EHR (Electronic Health Record) text with a medical image.

    <<<
    {text}
    >>>
    
    The possible cancer types are:
    - BRCA
    - UCEC
    - LGG
    - LUAD
    - BLCA
    Based on the EHR text and image, choose the single cancer type that best fits. 
    Output only the cancer name, with no additional text or explanation.
"""

# print(prompt_both.format(text="aaa"))
# exit()


cancer_dict = {
        "BRCA": "Breast Invasive Carcinoma",
        "UCEC": "Uterine Corpus Endometrial Carcinoma",
        "LGG": "Brain Lower Grade Glioma",
        "LUAD": "Lung Adenocarcinoma",
        "BLCA": "Bladder Urothelial Carcinoma"
    }

def image_only(cur_dict, rag_dict):
    ## Only image
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+cur_dict['image_path'],
                },
                {"type": "text", "text": prompt_image},
            ],
        }
    ]

    return messages

def text_only(cur_dict, rag_dict):
    ## Only text
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text.format(text=cur_dict['text'])},
            ],
        }
    ]
    return messages


def image_text(cur_dict, rag_dict):
    ## text and image
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+cur_dict['image_path'],
                },
                {"type": "text", "text": prompt_both.format(text=cur_dict['text'])},
            ],
        }
    ]
    return messages

def image_rag(cur_dict, rag_dict):
    # image rag
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+rag_dict['image_path'],
                },
                {"type": "text", "text": prompt_image},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": rag_dict['cancer_type']}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+cur_dict['image_path'],
                },
                {"type": "text", "text": prompt_image},
            ],
        },
    ]
    return messages

def text_rag(cur_dict, rag_dict):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text.format(text=rag_dict['text'])},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": rag_dict['cancer_type']}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text.format(text=cur_dict['text'])},
            ],
        },
    ]
    return messages

def image_text_rag(cur_dict, rag_dict):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+rag_dict['image_path'],
                },
                {"type": "text", "text": prompt_both.format(text=rag_dict['text'])},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": rag_dict['cancer_type']}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+cur_dict['image_path'],
                },
                {"type": "text", "text": prompt_both.format(text=cur_dict['text'])},
            ],
        },
    ]
    return messages


def image_text_rag_num(cur_dict, rag_dict):
    messages = []

    for d in rag_dict:
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+d['image_path'],
                },
                {"type": "text", "text": prompt_both.format(text=d['text'])},
            ],
        })
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": d['cancer_type']}],
        })

    messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "TCGA/"+cur_dict['image_path'],
                },
                {"type": "text", "text": prompt_both.format(text=cur_dict['text'])},
            ],
        })

    return messages


FUNC_TABLE = {
    "image_only": image_only,
    "text_only": text_only,
    "image_text": image_text,
    "image_rag": image_rag,
    "text_rag": text_rag,
    "image_text_rag":image_text_rag,
    "image_text_rag_num":image_text_rag_num
}

def get_prompt(exp_type, cur_dict, rag_dict):
    return FUNC_TABLE[exp_type](cur_dict, rag_dict)
