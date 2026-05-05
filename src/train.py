from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

MODEL_NAME = "distilbert-base-uncased"
SUICIDE_LABEL = "self.SuicideWatch"

SMALL_RUN = False
EPOCHS = 1 if SMALL_RUN else 5
MAX_LENGTH = 128 if SMALL_RUN else 256


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    acc = accuracy_score(labels, predictions)

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def convert_to_binary(example):
    return {"label": 1 if example["label"] == SUICIDE_LABEL else 0}


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss


def main():
    print("Dataset yükleniyor...")
    dataset = load_dataset("AIMH/SWMH")

    print("Binary label dönüşümü...")
    dataset = dataset.map(convert_to_binary)

    if SMALL_RUN:
        dataset["train"] = dataset["train"].select(range(3000))
        dataset["validation"] = dataset["validation"].select(range(1000))
        dataset["test"] = dataset["test"].select(range(1000))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    dataset = dataset.map(tokenize, batched=True)

    dataset = dataset.rename_column("label", "labels")
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    train_labels = np.array(dataset["train"]["labels"])
    class_0 = np.sum(train_labels == 0)
    class_1 = np.sum(train_labels == 1)

    total = class_0 + class_1
    class_weights = torch.tensor(
        [total / (2 * class_0), total / (2 * class_1)],
        dtype=torch.float
    )

    print("Class weights:", class_weights)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir="outputs/english_final",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=EPOCHS,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_strategy="steps",
        logging_steps=100,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("Model eğitiliyor...")
    trainer.train()

    print("\nValidation sonuçları:")
    val_results = trainer.evaluate(dataset["validation"])
    print(val_results)

    print("\nTest sonuçları:")
    test_results = trainer.evaluate(dataset["test"])
    print(test_results)


if __name__ == "__main__":
    main()