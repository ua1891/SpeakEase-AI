from pathlib import Path
from datasets import load_from_disk

# Locate the main project directory
project_root = Path(__file__).resolve().parents[1]

# Load both datasets from local storage
commongen_path = project_root / "data" / "raw" / "commongen"
aac_path = project_root / "data" / "raw" / "aac"

print("Loading CommonGen...")
commongen = load_from_disk(str(commongen_path))

print("\nLoading AAC Conversations...")
aac = load_from_disk(str(aac_path))

# Display dataset information
print("\n========== COMMONGEN ==========")
print(commongen)

print("\n========== AAC CONVERSATIONS ==========")
print(aac)

print("\nBoth datasets loaded successfully!")