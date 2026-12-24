
from pathlib import Path
from datasets import load_dataset

# Find the main project directory
project_root = Path(__file__).resolve().parents[1]

# Load AAC Conversations
dataset = load_dataset(
    "willwade/AACConversations",
    token=True
)

# Define local storage location
save_path = project_root / "data" / "raw" / "aac"

# Save dataset
dataset.save_to_disk(str(save_path))

print("\nAAC Conversations saved successfully!")
print("Location:", save_path)