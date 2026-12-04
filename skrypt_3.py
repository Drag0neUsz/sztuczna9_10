# Zad. 4. Przygotować skrypt pythona (skrypt_3), który będzie realizował prostą interakcję "prompt-odpowiedź" użytkownika z bazą RAG:
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_path = "models/embedding"
rag_path = "baza_rag_1.txt"
device = "cuda"


# c) wykorzysta zdefiniowaną przez Państwa funkcję do wyznaczenia podobieństw do wpisów w bazie RAG,
def podobienstwo_cosinusowe(wektor_a: torch.Tensor, wektor_b: torch.Tensor) -> float:
    # baze rag normalizuje przy tworzeniu a prompt normalizuje niżej w tym skyrpcie 
    return float(torch.dot(wektor_a, wektor_b).item())


def wyznacz_podobienstwa_rag(
    wektor_zapytania: torch.Tensor,
    rekordy_rag: list[dict],
) -> list[tuple[dict, float]]:
    """
    Wyznacza podobieństwo cosinusowe wektora zapytania do każdego wpisu w bazie RAG
    i zwraca listę par (rekord, podobieństwo) posortowaną malejąco.
    """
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


tokenizer = AutoTokenizer.from_pretrained(model_path)
print("<< Tokenizer gotowy")

model = AutoModel.from_pretrained(model_path)
model.to(device)
model.eval()
print(f"<< Model gotowy ({device})")

rag_records = json.loads(Path(rag_path).read_text(encoding="utf-8"))
print(f"<< Wczytano bazę RAG z pliku {rag_path} (liczba rekordów: {len(rag_records)})")

# a) umożliwi wprowadzenie promptu,
query = input("Zapytanie: [enter - domyślne] ")
if query.strip() == "":
    query = "Kim był jedyny ocalały z misji Odyssey 9?"
print(f"<< Zapytanie gotowe: {query}")

# Ad. Zad. 4d. Uwzględniamy parametr "Top K".
top_k = 3
print(f"<< Parametr Top K ustawiony na: {top_k}")

# b) dokona wektoryzacji promptu,
inputs = tokenizer(
    [query],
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
    query_vector = torch.sum(token_embeddings * attention_mask_expanded, dim=1) / torch.clamp(
        attention_mask_expanded.sum(dim=1), min=1e-9
    )
    query_vector = F.normalize(query_vector, p=2, dim=1)[0]

print(
    f"<< Wektor zapytania gotowy: kształt={tuple(query_vector.shape)}, "
    f"norma L2={torch.linalg.norm(query_vector).item():.4f}"
)

# c) wykorzysta zdefiniowaną przez Państwa funkcję do wyznaczenia podobieństw do wpisów w bazie RAG,
podobienstwa = wyznacz_podobienstwa_rag(query_vector, rag_records)
print(f"<< Wyznaczono podobieństwa cosinusowe dla {len(podobienstwa)} wpisów w bazie RAG")

# d) zwróci i wyświetli listę adekwatnych wpisów.
top_k_wyniki = podobienstwa[: top_k]
print(f"<< Lista {len(top_k_wyniki)} najbardziej adekwatnych wpisów (Top K = {top_k}):")
print("-" * 80)

for pozycja, (rekord, wynik_podobienstwa) in enumerate(top_k_wyniki, start=1):
    print(
        f"[{pozycja}] ID={rekord['id']} | "
        f"Podobieństwo cosinusowe: {wynik_podobienstwa:.4f}"
    )
    print(rekord["text"])
    print("-" * 80)
