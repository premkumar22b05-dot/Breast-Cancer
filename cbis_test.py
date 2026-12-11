import pandas as pd

csv_file = r"E:\BreastCancer\BreastCancerAI\cbis_raw\cbis-ddsm-breast-cancer-image-dataset\csv\mass_case_description_train_set.csv"

df = pd.read_csv(csv_file)

print(df[['pathology', 'cropped image file path']].head())
print("\nTotal rows:", len(df))