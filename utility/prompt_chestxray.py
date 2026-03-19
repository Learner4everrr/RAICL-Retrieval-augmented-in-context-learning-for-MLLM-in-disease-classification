prompt_image = (
        "You are provided with a medical image. "
        "The possible types are:\n"
        "- normal\n"
        "- calcified granuloma\n"
        "- calcinosis\n"
        "- opacity\n"
        "- scoliosis\n"
        "- cardiomegaly\n"
        "- spondylosis\n"
        "- granulomatous disease\n"
        "- fractures, bone\n"
        "- osteophyte\n"
        "- nodule\n"
        "- foreign bodies\n"
        "- atherosclerosis\n"
        "- cicatrix\n"
        "- granulomatous\n"
        "- pulmonary atelectasis\n\n"
        "Identify the disease shown in the image. "
        "Only output one of the 16 options above as your answer, "
        "with no additional text or explanation."
    )

prompt_text = (
        "You are given the following EHR (Electronic Health Record) text:\n\n"
        "<<<\n"
        "{text}\n"
        ">>>\n\n"
        "The possible types are:\n"
        "- normal\n"
        "- calcified granuloma\n"
        "- calcinosis\n"
        "- opacity\n"
        "- scoliosis\n"
        "- cardiomegaly\n"
        "- spondylosis\n"
        "- granulomatous disease\n"
        "- fractures, bone\n"
        "- osteophyte\n"
        "- nodule\n"
        "- foreign bodies\n"
        "- atherosclerosis\n"
        "- cicatrix\n"
        "- granulomatous\n"
        "- pulmonary atelectasis\n\n"
        "Identify the disease shown in the image. "
        "Only output one of the 16 options above as your answer, "
        "with no additional text or explanation."
    )

prompt_both = (
    "You are given the following EHR (Electronic Health Record) text with a medical image. \n\n"
    "<<<\n"
    "{text}\n"
    ">>>\n\n"
    "The possible types are:\n"
    "- normal\n"
    "- calcified granuloma\n"
    "- calcinosis\n"
    "- opacity\n"
    "- scoliosis\n"
    "- cardiomegaly\n"
    "- spondylosis\n"
    "- granulomatous disease\n"
    "- fractures, bone\n"
    "- osteophyte\n"
    "- nodule\n"
    "- foreign bodies\n"
    "- atherosclerosis\n"
    "- cicatrix\n"
    "- granulomatous\n"
    "- pulmonary atelectasis\n\n"
    "Identify the disease shown in the image. "
    "Only output one of the 16 options above as your answer, "
    "with no additional text or explanation."
)



# print(prompt_both.format(text="aaa"))
# exit()


def image_only(cur_dict, rag_dict):
    ## Only image
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "ChestXray/"+cur_dict['image_path'],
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
                    "image": "ChestXray/"+cur_dict['image_path'],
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
                    "image": "ChestXray/"+rag_dict['image_path'],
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
                    "image": "ChestXray/"+cur_dict['image_path'],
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
                    "image": "ChestXray/"+rag_dict['image_path'],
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
                    "image": "ChestXray/"+cur_dict['image_path'],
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
                    "image": "ChestXray/"+d['image_path'],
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
                    "image": "ChestXray/"+cur_dict['image_path'],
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
