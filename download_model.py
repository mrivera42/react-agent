from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForCausalLM
import torch

model_id = "google/gemma-3-1b-it"

model = Gemma3ForCausalLM.from_pretrained(
    model_id
).eval()



tokenizer = AutoTokenizer.from_pretrained(model_id)

save_dir = 'gemma-1b'
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)