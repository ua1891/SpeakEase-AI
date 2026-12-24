from datasets import load_dataset

dataset = load_dataset("allenai/common_gen")

dataset.save_to_disk("data/raw/commongen")

print("CommonGen dataset saved successfully!")