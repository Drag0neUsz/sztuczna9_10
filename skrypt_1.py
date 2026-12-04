import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "models/llm"
device = "cuda"

tokenizer = AutoTokenizer.from_pretrained(model_path)
print("<< Tokenizer gotowy")

model = AutoModelForCausalLM.from_pretrained(model_path)
model.to(device)
model.eval()
print(f"<< Model gotowy")

query = input("Zapytanie: [enter - domyślne] ")
if query.strip() == "":
    query = "Wyjaśnij krótko, czym jest sztuczna inteligencja."

#hardcoded wartosć temperatury 
temperature = 0.3

#taką templatkę przyjmuje bielik1.5B według strony na huggingface
messages = [{"role": "user", "content": query}]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
).to(device)
print("<< Zapytanie gotowe")

# mechanizm uwzględniania temperatury w generowaniu
generate_kwargs = {
    "max_new_tokens": 256,
    "pad_token_id": tokenizer.eos_token_id,
}
if temperature > 0:
    generate_kwargs["do_sample"] = True
    generate_kwargs["temperature"] = temperature
else:
    generate_kwargs["do_sample"] = False

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        **generate_kwargs,
    )

outputs_extracted = outputs[:, inputs["input_ids"].shape[-1]:][0]
answer = tokenizer.decode(outputs_extracted, skip_special_tokens=True)
print("<< Odpowiedź gotowa")
print(f"Odpowiedź: {answer}")
