from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

# 1. Model do wektoryzacji
emb_name = "sdadas/mmlw-retrieval-roberta-base"
emb_dir = "models/embedding"

print(f"Pobieranie modelu embeddingowego: {emb_name}...")
AutoTokenizer.from_pretrained(emb_name).save_pretrained(emb_dir)
AutoModel.from_pretrained(emb_name).save_pretrained(emb_dir)
print(f"Zapisano w: {emb_dir}")

# 2. Model LLM
llm_name = "speakleash/Bielik-1.5B-v3.0-Instruct"
llm_dir = "models/llm"

print(f"Pobieranie modelu LLM: {llm_name}...")
AutoTokenizer.from_pretrained(llm_name).save_pretrained(llm_dir)
AutoModelForCausalLM.from_pretrained(llm_name).save_pretrained(llm_dir)
print(f"Zapisano w: {llm_dir}")