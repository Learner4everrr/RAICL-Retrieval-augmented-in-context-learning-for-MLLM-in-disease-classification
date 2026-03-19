prompt_image = (
        "You are provided with a medical image. "
        "Based on the image alone, determine the specific disease the patient is most likely to have. "
        "Please provide the full, detailed name of the disease, including any subtypes or specific classifications if available. "
        "Output only the disease name, with no additional text, explanation, or generalizations."
    )

prompt_text = (
        "You are given the following EHR (Electronic Health Record) text:\n\n"
        "<<<\n"
        "{text}\n"
        ">>>\n\n"
        "Based on the text alone, determine the specific disease the patient is most likely to have. "
        "Please provide the full, detailed name of the disease, including any subtypes or specific classifications if available. "
        "Output only the disease name, with no additional text, explanation, or generalizations."
    )

prompt_both = (
    "You are given the following EHR (Electronic Health Record) text with a medical image. \n\n"
    "<<<\n"
    "{text}\n"
    ">>>\n\n"
    "Based on the text and image, determine the specific disease the patient is most likely to have. "
    "Please provide the full, detailed name of the disease, including any subtypes or specific classifications if available. "
    "Output only the disease name, with no additional text, explanation, or generalizations."
)
