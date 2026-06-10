from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from PIL import Image
import torch

model_name = "Qwen/Qwen2-VL-2B-Instruct"

processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_name,
    trust_remote_code=True,
    device_map="auto"
)

image = Image.open("sunflower_yellow_flowers_215332.jpg")

# 🔥 CORRECT QWEN MESSAGE FORMAT
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "What is in this image?"}
        ]
    }
]

# 🔥 APPLY CHAT TEMPLATE (MOST IMPORTANT FIX)
text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = processor(
    text=text,
    images=image,
    return_tensors="pt"
)

inputs = {k: v.to(model.device) for k, v in inputs.items()}

outputs = model.generate(**inputs, max_new_tokens=100)

result = processor.decode(outputs[0], skip_special_tokens=True)

print(result) 