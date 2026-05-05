from datasets import load_dataset
import pandas as pd
import re
import os

SUICIDE_LABEL = "self.SuicideWatch"


def convert_to_binary(example):
    return {"label": 1 if example["label"] == SUICIDE_LABEL else 0}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.replace("\n", " ").replace("\r", " ")

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"[*`_~]", " ", text)

    text = re.sub(r"[!?]{2,}", "!", text)
    text = re.sub(r"\.{2,}", ".", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def main():
    print("Dataset yükleniyor...")
    dataset = load_dataset("AIMH/SWMH")

    print("Binary label dönüşümü...")
    dataset = dataset.map(convert_to_binary)

    def apply_cleaning(example):
        example["clean_text"] = clean_text(example["text"])
        return example

    print("Metinler temizleniyor...")
    dataset = dataset.map(apply_cleaning)

    os.makedirs("data/cleaned", exist_ok=True)

    print("CSV olarak kaydediliyor...")
    dataset["train"].to_csv("data/cleaned/train_cleaned.csv", index=False)
    dataset["validation"].to_csv("data/cleaned/validation_cleaned.csv", index=False)
    dataset["test"].to_csv("data/cleaned/test_cleaned.csv", index=False)

    print("Tamamlandı.\n")

    print("Örnek karşılaştırma:\n")
    for i in range(3):
        print(f"--- Örnek {i+1} ---")
        print("ORİJİNAL:")
        print(dataset["train"][i]["text"])
        print("\nTEMİZLENMİŞ:")
        print(dataset["train"][i]["clean_text"])
        print("\nLabel:", dataset["train"][i]["label"])
        print()


if __name__ == "__main__":
    main()