import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "models/llm"
device = "mps"

# Tokenizer (do zamiany tekstu na tokeny i w drugą stronę)
tokenizer = AutoTokenizer.from_pretrained(model_path)
print("<< Tokenizer gotowy")

# Model (wysyłamy na dostępne urządzenie: MPS / CUDA / CPU)
model = AutoModelForCausalLM.from_pretrained(model_path)
model.to(device)
model.eval()
print(f"<< Model gotowy")

# Zapytanie użytkownika z zastosowaniem szablonu czatu modelu Instruct
query = input("Zapytanie: [enter - domyślne] ")
if query.strip() == "":
    query = "Wyjaśnij krótko, czym jest sztuczna inteligencja."

messages = [{"role": "user", "content": query}]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
).to(device)
print("<< Zapytanie gotowe")

# Generowanie odpowiedzi
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        pad_token_id=tokenizer.eos_token_id,
    )

outputs_extracted = outputs[:, inputs["input_ids"].shape[-1]:][0]
answer = tokenizer.decode(outputs_extracted, skip_special_tokens=True)
print("<< Odpowiedź gotowa")
print(f"Odpowiedź: {answer}")
