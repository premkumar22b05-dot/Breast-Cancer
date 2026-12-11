import pandas as pd
import os

csv_path = r"cbis_raw\cbis-ddsm-breast-cancer-image-dataset\csv\mass_case_description_train_set.csv"
jpeg_root = r"cbis_raw\cbis-ddsm-breast-cancer-image-dataset\jpeg"

df = pd.read_csv(csv_path)

img_path = df.iloc[0]["cropped image file path"]

print("CSV Path:")
print(img_path)

# Get all UID folders from path
parts = img_path.split("/")

print("\nSearching UIDs:")

for p in parts:
    if p.startswith("1.3.6.1.4.1"):
        print(p)

print("\nSearching image...")

found = []

for root, dirs, files in os.walk(jpeg_root):
    for file in files:
        if file.endswith(".dcm") and "000000" in file:
            for p in parts:
                if p in root:
                    found.append(os.path.join(root,file))

if found:
    print("\n✅ Image found:")
    for f in found:
        print(f)
else:
    print("\n❌ Image not found")