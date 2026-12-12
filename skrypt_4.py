# Zad. 5. Przygotować skrypt pythona (skrypt_4) oparty na skryptach skrypt_1, skrypt_2 i skrypt_3,
# i realizujący pełne przetwarzanie z wykorzystaniem RAG - w szczególności łączący oryginalny prompt
# z wiedzą kontekstową pozyskaną z bazy RAG.

import gc
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

EMBEDDING_MODEL_PATH = "models/embedding"
LLM_MODEL_PATH = "models/llm"
KNOWLEDGE_PATH = "wiedza_1.txt"  # "wiedza_{1,2}.txt"
DEVICE = "cuda"

# Ad. Zad. 4d. Uwzględniamy parametr "Top K".
TOP_K = 3

# Ad. Zad. 2. Uwzględniamy parametr "temperatura".
TEMPERATURE = 0.3


# Zad. 3b) wykorzysta zdefiniowaną przez Państwa funkcję i podzieli pobrany tekst na fragmenty (ang. chunks) zawierające pełne zdania,
def podziel_na_fragmenty(tekst: str) -> list[str]:
    bloki = re.split(r"\n\s*\n", tekst.strip())
    fragmenty: list[str] = []

    for blok in bloki:
        blok = blok.strip()
        if not blok:
            continue

        # wariant 2 do tabelek
        if "|" in blok:
            fragmenty.append(blok)
            continue

        # wariant 1 cały tekst
        tekst_jednoliniowy = " ".join(blok.splitlines())
        zdania = [
            z.strip()
            for z in re.split(r"(?<=[.!?])\s+", tekst_jednoliniowy)
            if z.strip()
        ]

        fragmenty.extend(zdania)

    return fragmenty


def wektoryzuj_teksty(
    teksty: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: str,
) -> torch.Tensor:
    inputs = tokenizer(
        teksty,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        token_embeddings = outputs.last_hidden_state
        attention_mask_expanded = (
            inputs["attention_mask"]
            .unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )
        wektory = torch.sum(token_embeddings * attention_mask_expanded, dim=1) / torch.clamp(
            attention_mask_expanded.sum(dim=1), min=1e-9
        )
        wektory = F.normalize(wektory, p=2, dim=1)

    return wektory


# Zad. 4c) wykorzysta zdefiniowaną przez Państwa funkcję do wyznaczenia podobieństw do wpisów w bazie RAG,
def podobienstwo_cosinusowe(wektor_a: torch.Tensor, wektor_b: torch.Tensor) -> float:
    return float(torch.dot(wektor_a, wektor_b).item())


def wyznacz_podobienstwa_rag(
    wektor_zapytania: torch.Tensor,
    rekordy_rag: list[dict],
) -> list[tuple[dict, float]]:
    wyniki: list[tuple[dict, float]] = []

    for rekord in rekordy_rag:
        wektor_rekordu = torch.tensor(
            rekord["vec"],
            dtype=wektor_zapytania.dtype,
            device=wektor_zapytania.device,
        )
        podobienstwo = podobienstwo_cosinusowe(wektor_zapytania, wektor_rekordu)
        wyniki.append((rekord, podobienstwo))

    wyniki.sort(key=lambda element: element[1], reverse=True)
    return wyniki


# Zad. 4a) umożliwi wprowadzenie promptu,
query = input("Zapytanie: [enter - domyślne] ")
if query.strip() == "":
    query = "Kim był jedyny ocalały z misji Odyssey 9?"
print(f"<< Zapytanie gotowe: {query}")


# na bazie skrypt_2.py
knowledge_file = Path(KNOWLEDGE_PATH)
kontekst_rag = ""

if knowledge_file.is_file():
    emb_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_PATH)
    emb_model = AutoModel.from_pretrained(EMBEDDING_MODEL_PATH).to(DEVICE)
    emb_model.eval()
    print(f"<< Model embeddingowy gotowy")

    # Zad. 3a) z pliku tekstowego pobierze opis dodatkowej wiedzy,
    tekst_wiedzy = knowledge_file.read_text(encoding="utf-8")
    print(f"<< Wczytano {KNOWLEDGE_PATH} ({len(tekst_wiedzy)} znaków)")

    # Zad. 3b) wykorzysta zdefiniowaną przez Państwa funkcję i podzieli pobrany tekst na fragmenty (ang. chunks) zawierające pełne zdania,
    fragmenty = podziel_na_fragmenty(tekst_wiedzy)
    print(f"<< fragmenty w rag={len(fragmenty)}")

    # Zad. 3c) dokona wektoryzacji fragmentów tekstu, (baza przechowywana wyłącznie w pamięci)
    wektory_fragmentow = wektoryzuj_teksty(fragmenty, emb_tokenizer, emb_model, DEVICE)
    rekordy_rag = [
        {
            "id": indeks,
            "text": fragment,
            "vec": wektor.cpu().tolist(),
        }
        for indeks, (fragment, wektor) in enumerate(zip(fragmenty, wektory_fragmentow))
    ]
    print(f"<< rag gotowe={len(rekordy_rag)} poz")

    # Zad. 4b) dokona wektoryzacji promptu,
    query_vector = wektoryzuj_teksty([query], emb_tokenizer, emb_model, DEVICE)[0]

    # Zad. 4c) wykorzysta zdefiniowaną przez Państwa funkcję do wyznaczenia podobieństw do wpisów w bazie RAG,
    podobienstwa = wyznacz_podobienstwa_rag(query_vector, rekordy_rag)

    # Zad. 4d) zwróci i wyświetli listę adekwatnych wpisów.
    top_k_wyniki = podobienstwa[:TOP_K]
    print(f"<< Wybrane Top {TOP_K}: ")
    print("-" * 80)
    for pozycja, (rekord, wynik_podobienstwa) in enumerate(top_k_wyniki, start=1):
        print(f"[{pozycja}] ID={rekord['id']} | Podobieństwo: {wynik_podobienstwa:.4f}")
        print(rekord["text"])
        print("-" * 80)

    kontekst_rag = "\n\n".join(rekord["text"] for rekord, _ in top_k_wyniki)

    del emb_model, emb_tokenizer, wektory_fragmentow, query_vector
    gc.collect()
    if DEVICE.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
else:
    print(f"<< Nie znaleziono pliku wiedzy '{KNOWLEDGE_PATH}' - kontekst RAG będzie pusty")



# w szczególności łączący oryginalny prompt z wiedzą kontekstową pozyskaną z bazy RAG.
system_prompt = (
    "Odpowiedz krótko i precyzyjnie na pytanie użytkownika. "
    "Jeśli poniżej podano kontekst, wykorzystaj zawarte w nim informacje jako główne źródło odpowiedzi.\n\n"
    f"Kontekst:\n{kontekst_rag}"
)
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": query},
]

# na bazie skrypt_1.py
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH)

final_prompt = llm_tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=False,
)
print("\n<< Finalny prompt")
print("=" * 80)
print(final_prompt)
print("=" * 80)

llm_model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_PATH).to(DEVICE)
llm_model.eval()
print(f"<< Model LLM gotowy")

inputs = llm_tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
).to(DEVICE)

# Ad. Zad. 2. Uwzględniamy parametr "temperatura".
generate_kwargs = {
    "max_new_tokens": 256,
    "pad_token_id": llm_tokenizer.eos_token_id,
}
if TEMPERATURE > 0:
    generate_kwargs["do_sample"] = True
    generate_kwargs["temperature"] = TEMPERATURE
else:
    generate_kwargs["do_sample"] = False

with torch.no_grad():
    outputs = llm_model.generate(
        **inputs,
        **generate_kwargs,
    )

outputs_extracted = outputs[:, inputs["input_ids"].shape[-1] :][0]
answer = llm_tokenizer.decode(outputs_extracted, skip_special_tokens=True)
print("<< Odpowiedź gotowa")
print(f"\nOdpowiedź:\n{answer}")
