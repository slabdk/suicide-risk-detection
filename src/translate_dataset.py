from datasets import load_dataset
from transformers import MarianMTModel, MarianTokenizer
import pandas as pd
import os
import csv

MODEL_NAME = "Helsinki-NLP/opus-mt-tc-big-en-tr"
SUICIDE_LABEL = "self.SuicideWatch"
BATCH_SIZE = 4


def convert_to_binary(example):
    return {"label": 1 if example["label"] == SUICIDE_LABEL else 0}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    return text.strip()

print("Batch çeviri başladı...")
def translate_batch(texts, tokenizer, model):
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    outputs = model.generate(**inputs, max_length=512)
    return [tokenizer.decode(t, skip_special_tokens=True) for t in outputs]
print("Batch çeviri bitti.")


def count_existing_rows(output_path: str) -> int:
    if not os.path.exists(output_path):
        return 0

    with open(output_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        row_count = sum(1 for _ in reader)

    # header varsa 1 çıkar
    return max(row_count - 1, 0)


def append_rows(output_path: str, rows: list[dict]):
    file_exists = os.path.exists(output_path)

    with open(output_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["text_en", "text_tr", "label"])

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)


def translate_split(split_data, split_name, tokenizer, model):
    os.makedirs("data/translated", exist_ok=True)
    output_path = f"data/translated/{split_name}_translated.csv"

    start_index = count_existing_rows(output_path)

    if start_index > 0:
        print(f"{split_name} için devam ediliyor: {start_index} kayıt zaten var.")
    else:
        print(f"{split_name} için yeni çeviri başlıyor.")

    texts = split_data["clean_text"]
    labels = split_data["label"]

    for i in range(start_index, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i + BATCH_SIZE]
        batch_labels = labels[i:i + BATCH_SIZE]

        translated_texts = translate_batch(batch_texts, tokenizer, model)

        rows = []
        for original, translated, label in zip(batch_texts, translated_texts, batch_labels):
            rows.append({
                "text_en": original,
                "text_tr": translated,
                "label": label
            })

        append_rows(output_path, rows)
        print(f"{split_name}: {min(i + BATCH_SIZE, len(texts))}/{len(texts)} tamamlandı")

    print(f"{split_name} çevirisi bitti -> {output_path}")


def main():
    print("Dataset yükleniyor...")
    dataset = load_dataset("AIMH/SWMH")

    print("Binary dönüşüm yapılıyor...")
    dataset = dataset.map(convert_to_binary)

    def apply_cleaning(example):
        example["clean_text"] = clean_text(example["text"])
        return example

    print("Metinler temizleniyor...")
    dataset = dataset.map(apply_cleaning)

    print("Çeviri modeli yükleniyor...")
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)

    translate_split(dataset["train"], "train", tokenizer, model)
    translate_split(dataset["validation"], "validation", tokenizer, model)
    translate_split(dataset["test"], "test", tokenizer, model)

    print("Tüm çeviri işlemleri tamamlandı.")


if __name__ == "__main__":
    main()