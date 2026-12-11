import os
import pandas as pd
from tqdm import tqdm
import shutil

csv_path = r"cbis_raw\cbis-ddsm-breast-cancer-image-dataset\csv\mass_case_description_train_set.csv"

jpeg_root = r"cbis_raw\cbis-ddsm-breast-cancer-image-dataset\jpeg"

output = "dataset"

os.makedirs(output + "/BENIGN", exist_ok=True)
os.makedirs(output + "/MALIGNANT", exist_ok=True)


df = pd.read_csv(csv_path)


# Create JPEG UID mapping
image_map = {}

for folder in os.listdir(jpeg_root):
    folder_path = os.path.join(jpeg_root, folder)

    if os.path.isdir(folder_path):
        images = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith(".jpg")
        ]

        if images:
            image_map[folder] = os.path.join(folder_path, images[0])


print("JPEG folders found:", len(image_map))


count = 0
missing = 0


for _, row in tqdm(df.iterrows(), total=len(df)):

    csv_path_value = row["cropped image file path"]

    parts = csv_path_value.split("/")

    # second UID = image UID
    image_uid = parts[-2]

    label = row["pathology"]

    if image_uid in image_map:

        src = image_map[image_uid]

        if label == "BENIGN":
            dst = f"{output}/BENIGN/{count}.jpg"
        else:
            dst = f"{output}/MALIGNANT/{count}.jpg"

        shutil.copy(src, dst)

        count += 1

    else:
        missing += 1


print("\nConversion completed")
print("Images copied:", count)
print("Missing:", missing)