from datasets import load_dataset

print("1) import tamam")
print("2) dataset yükleniyor...")

dataset = load_dataset("AIMH/SWMH")

print("3) dataset yüklendi")
print(dataset)

SUICIDE_LABEL = "self.SuicideWatch"

def convert_to_binary(example):
    example["binary_label"] = 1 if example["label"] == SUICIDE_LABEL else 0
    return example

dataset = dataset.map(convert_to_binary)

print("\nİlk 5 train verisi:")
for i in range(5):
    print(dataset["train"][i])

train_labels = dataset["train"]["binary_label"]
val_labels = dataset["validation"]["binary_label"]
test_labels = dataset["test"]["binary_label"]

print("\nTrain dağılımı:")
print("0 sayısı:", train_labels.count(0))
print("1 sayısı:", train_labels.count(1))

print("\nValidation dağılımı:")
print("0 sayısı:", val_labels.count(0))
print("1 sayısı:", val_labels.count(1))

print("\nTest dağılımı:")
print("0 sayısı:", test_labels.count(0))
print("1 sayısı:", test_labels.count(1))