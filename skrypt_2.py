# Zad. 3. Przygotować skrypt pythona (skrypt_2), który utworzy bazę RAG: (a jest niżej!!!):
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_PATH = "models/embedding"
PLIKI = [
    ("wiedza_1.txt", "baza_rag_1.txt"),
    ("wiedza_2.txt", "baza_rag_2.txt"),
]
ZDANIA_NA_FRAGMENT = 2
DEVICE = "cuda"


# b) wykorzysta zdefiniowaną przez Państwa funkcję i podzieli pobrany tekst na fragmenty (ang. chunks) zawierające pełne zdania,
def podziel_na_fragmenty(tekst: str, zdania_na_fragment: int = 2) -> list[str]:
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

        for i in range(0, len(zdania), zdania_na_fragment):
            fragmenty.append(" ".join(zdania[i : i + zdania_na_fragment]))

    return fragmenty



# c) załaduje model do wektoryzacji fragmentów tekstu,
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
print("<< Tokenizer gotowy")

model = AutoModel.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()
print(f"<< Model gotowy ({DEVICE})")

for plik_wiedzy, plik_bazy in PLIKI:
    # a) z pliku tekstowego pobierze opis dodatkowej wiedzy,
    tekst_wiedzy = Path(plik_wiedzy).read_text(encoding="utf-8")
    print(f"<< Wczytano {plik_wiedzy} ({len(tekst_wiedzy)} znaków)")

    fragmenty = podziel_na_fragmenty(tekst_wiedzy, zdania_na_fragment=ZDANIA_NA_FRAGMENT)
    print(f"<< Liczba fragmentów ({plik_wiedzy}): {len(fragmenty)}")
    for indeks, fragment in enumerate(fragmenty):
        print(f"[{indeks}] {fragment}")

    # c) dokona wektoryzacji fragmentów tekstu,
    inputs = tokenizer(
        fragmenty,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(DEVICE)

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

    print(f"<< Wektory gotowe ({plik_wiedzy}): {tuple(wektory.shape)}")

    # d) zapisze do pliku tekstowego rekordy bazy RAG.
    rekordy_rag = [
        {
            "id": indeks,
            "text": fragment,
            "vec": wektor.cpu().tolist(),
        }
        for indeks, (fragment, wektor) in enumerate(zip(fragmenty, wektory))
    ]

    Path(plik_bazy).write_text(
        json.dumps(rekordy_rag, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"<< Zapisano {len(rekordy_rag)} rekordów do {plik_bazy}")
