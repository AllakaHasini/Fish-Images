import os
from PIL import Image, UnidentifiedImageError

# -----------------------------
# Path to your dataset
# -----------------------------
DATA_DIR = r"C:\Users\allak\Documents\guvi\mini5\data\Fish_Dataset\Fish_Dataset"

# -----------------------------
# Scan and clean
# -----------------------------
bad_files = []

for root, dirs, files in os.walk(DATA_DIR):
    for file in files:
        file_path = os.path.join(root, file)
        try:
            # Try to open image
            img = Image.open(file_path)
            img.verify()  # Check integrity
        except (UnidentifiedImageError, OSError):
            print(f"❌ Removing bad file: {file_path}")
            bad_files.append(file_path)
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"⚠️ Could not delete {file_path}: {e}")

print("\n✅ Cleaning complete!")
print(f"Total bad files removed: {len(bad_files)}")
