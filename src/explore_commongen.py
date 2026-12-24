
from datasets import load_dataset

# Download and load dataset
dataset = load_dataset("allenai/common_gen")

# Display complete dataset structure
print("\nDataset Structure:")
print(dataset)

# Display object type
print("\nDataset Type:")
print(type(dataset))

# Display available splits
print("\nDataset Splits:")
print(dataset.keys())

# Display number of records
print("\nNumber of Records:")
print("Training:", len(dataset["train"]))
print("Validation:", len(dataset["validation"]))
print("Testing:", len(dataset["test"]))

# Display column names
print("\nColumn Names:")
print(dataset["train"].column_names)

# Display first record
print("\nFirst Record:")
print(dataset["train"][0])

# Identify input and target
X = dataset["train"][0]["concepts"]
Y = dataset["train"][0]["target"]

print("\nInput (X):", X)
print("Target (Y):", Y)
