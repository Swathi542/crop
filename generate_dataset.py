import numpy as np
import pandas as pd
import os

# Set seed for reproducibility
np.random.seed(42)

# Define crop agronomic profiles: (mean, std) for each feature
# Features: [N, P, K, temperature, humidity, ph, rainfall]
crop_profiles = {
    "rice": [(80.0, 8.0), (47.5, 4.0), (40.0, 2.0), (23.6, 1.5), (82.2, 2.5), (6.4, 0.3), (236.1, 15.0)],
    "maize": [(77.5, 10.0), (48.2, 4.0), (19.7, 1.5), (22.3, 1.5), (65.0, 3.5), (6.2, 0.2), (84.7, 8.0)],
    "chickpea": [(40.0, 8.0), (67.5, 5.0), (79.8, 2.0), (18.8, 1.0), (16.8, 1.0), (7.3, 0.4), (80.0, 6.0)],
    "kidneybeans": [(20.7, 6.0), (67.5, 5.0), (20.0, 1.5), (20.1, 2.0), (58.0, 3.0), (5.7, 0.15), (105.8, 15.0)],
    "pigeonpeas": [(20.7, 6.0), (67.7, 4.0), (20.2, 1.5), (27.7, 3.5), (57.3, 5.0), (5.7, 0.5), (149.4, 20.0)],
    "mothbeans": [(21.4, 6.0), (48.0, 5.0), (20.1, 1.5), (28.1, 1.2), (53.1, 4.0), (6.8, 0.6), (51.1, 8.0)],
    "mungbean": [(20.9, 6.0), (47.2, 4.0), (19.8, 1.5), (28.5, 0.6), (85.4, 2.0), (6.7, 0.2), (48.4, 5.0)],
    "blackgram": [(40.0, 8.0), (67.5, 5.0), (19.2, 1.5), (29.9, 2.0), (65.1, 2.5), (7.1, 0.25), (67.8, 3.0)],
    "lentil": [(18.7, 6.0), (68.3, 5.0), (19.4, 1.5), (24.5, 3.0), (64.8, 2.5), (6.3, 0.25), (45.6, 3.0)],
    "pomegranate": [(21.8, 6.0), (18.2, 4.0), (40.2, 2.0), (21.8, 1.5), (90.1, 2.0), (6.4, 0.4), (107.5, 8.0)],
    "banana": [(100.2, 8.0), (82.0, 5.0), (50.1, 2.0), (27.3, 1.0), (80.3, 2.5), (5.9, 0.25), (104.6, 5.0)],
    "mango": [(20.8, 6.0), (27.1, 4.0), (29.9, 1.5), (31.2, 1.8), (50.1, 2.5), (5.7, 0.5), (94.7, 2.5)],
    "grapes": [(23.2, 6.0), (132.5, 5.0), (200.1, 1.5), (23.8, 4.5), (81.8, 1.2), (6.0, 0.4), (69.6, 3.0)],
    "watermelon": [(99.4, 6.0), (17.0, 4.0), (50.2, 1.5), (25.5, 0.6), (85.1, 2.0), (6.4, 0.2), (50.7, 4.0)],
    "muskmelon": [(100.3, 6.0), (17.7, 4.0), (50.0, 1.5), (28.6, 0.6), (92.1, 1.0), (6.3, 0.15), (24.6, 2.0)],
    "apple": [(20.8, 6.0), (134.2, 5.0), (199.8, 1.5), (22.6, 0.6), (92.3, 1.2), (5.9, 0.2), (112.9, 5.0)],
    "orange": [(39.8, 8.0), (16.5, 4.0), (10.0, 1.5), (22.7, 4.5), (92.1, 1.2), (7.0, 0.4), (110.4, 5.0)],
    "papaya": [(49.8, 8.0), (59.0, 4.0), (50.0, 1.5), (33.7, 4.0), (92.4, 1.2), (6.7, 0.12), (142.6, 35.0)],
    "coconut": [(21.9, 6.0), (16.9, 4.0), (30.0, 1.5), (27.4, 1.0), (94.8, 2.0), (5.9, 0.25), (175.6, 20.0)],
    "cotton": [(117.8, 8.0), (46.2, 5.0), (19.5, 1.5), (23.9, 0.9), (79.8, 2.0), (6.9, 0.4), (80.3, 8.0)],
    "jute": [(78.4, 8.0), (46.8, 4.0), (39.9, 2.0), (24.9, 0.9), (79.6, 4.0), (6.7, 0.4), (174.7, 10.0)],
    "coffee": [(101.4, 8.0), (28.7, 5.0), (29.9, 1.5), (25.5, 1.0), (58.8, 3.0), (6.7, 0.3), (158.0, 15.0)]
}

# Settings
samples_per_crop = 120
features_list = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
data_rows = []

print("Generating synthetic crop dataset...")

# Generate distributions for each crop
for crop, profiles in crop_profiles.items():
    crop_data = {}
    for i, feature in enumerate(features_list):
        mean, std = profiles[i]
        # Generate normal distribution
        values = np.random.normal(mean, std, samples_per_crop)
        
        # Apply physical constraints
        if feature in ['N', 'P', 'K', 'rainfall']:
            values = np.clip(values, 0, None)
        elif feature == 'humidity':
            values = np.clip(values, 0, 100)
        elif feature == 'ph':
            values = np.clip(values, 3.5, 10.0)
            
        crop_data[feature] = values
    
    crop_df = pd.DataFrame(crop_data)
    crop_df['label'] = crop
    data_rows.append(crop_df)

# Concatenate all crops
df = pd.concat(data_rows, ignore_index=True)

# 1. Introduce some missing values (NaN) to test our data cleaner
# We will inject 15 random NaNs in the numeric features
for _ in range(15):
    row_idx = np.random.randint(0, len(df))
    col_idx = np.random.randint(0, len(features_list))
    col_name = features_list[col_idx]
    df.at[row_idx, col_name] = np.nan

# 2. Introduce a few duplicate rows to test duplicate removal
duplicates = df.sample(n=5, random_state=42)
df = pd.concat([df, duplicates], ignore_index=True)

# Shuffle the final dataset
df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

# Save to CSV
csv_filename = "Crop_recommendation.csv"
df.to_csv(csv_filename, index=False)

print(f"Dataset saved successfully to '{csv_filename}'.")
print(f"Total Rows: {len(df)}, Features: {features_list}, Target: label")
print(f"Unique Crops Count: {df['label'].nunique()}")
