import torch
from diffusers import StableDiffusionPipeline
model_id = "runwayml/stable-diffusion-v1-5" 
pipe = StableDiffusionPipeline.from_pretrained(model_id) 
#  DO NOT use float16 on CPU
pipe = pipe.to("cpu") 
prompt = "A Boy Stnading in an village" 
image = pipe(prompt).images[0] 
image.save("generated.png") 
print("Image saved successfully!")    