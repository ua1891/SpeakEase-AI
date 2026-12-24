from datasets import load_dataset

# Download AAC Conversations
dataset = load_dataset(
    "willwade/AACConversations",
    token=True
)

print("\nDataset Structure:")
print(dataset)

print("\nAvailable Splits:")
print(dataset.keys())

print("\nColumn Names:")
print(dataset["train"].column_names)

print("\nFirst Record:")
print(dataset["train"][0])

print("\nNumber of Records:")
for split in dataset.keys():
    print(split, ":", len(dataset[split]))