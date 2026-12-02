import os
import pandas as pd
import numpy as np

csv_path = os.path.join('datasets', 'raw', 'District-wise, season-wise crop production statistics from 1997.csv')
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

print("="*60)
print("1. 2015 ANALYSIS")
print("="*60)
df_2015 = df[df['Crop_Year'] == 2015]
print("2015 record count:", len(df_2015))
print("2015 states:", df_2015['State_Name'].value_counts().to_dict())
print("2015 districts count:", df_2015['District_Name'].nunique())
print("2015 seasons:", df_2015['Season'].value_counts().to_dict())
print("2015 unique crops:", df_2015['Crop'].nunique())
print("Target crops present in 2015:", df_2015[df_2015['Crop'].isin([
    'Rice', 'Wheat', 'Maize', 'Cotton(lint)', 'Soyabean', 'Arhar/Tur', 'Potato', 'Onion', 'Tomato'
])]['Crop'].value_counts().to_dict())

print("\n" + "="*60)
print("2. 1997 ANALYSIS")
print("="*60)
df_1997 = df[df['Crop_Year'] == 1997]
print("1997 record count:", len(df_1997))
print("1997 states count:", df_1997['State_Name'].nunique())
print("1997 districts count:", df_1997['District_Name'].nunique())
print("1997 missing production count:", int(df_1997['Production'].isnull().sum()))
print("1997 zero production count:", int((df_1997['Production'] == 0).sum()))
target_crops = ['Rice', 'Wheat', 'Maize', 'Cotton(lint)', 'Soyabean', 'Arhar/Tur', 'Potato', 'Onion', 'Tomato']
print("1997 target crops records:")
for c in target_crops:
    sub = df_1997[df_1997['Crop'] == c]
    print(f"  {c}: {len(sub)} records, missing prod: {sub['Production'].isnull().sum()}, zero prod: {(sub['Production']==0).sum()}")

print("\n" + "="*60)
print("3. TOMATO ANALYSIS")
print("="*60)
df_tom = df[df['Crop'] == 'Tomato']
print("Tomato total records:", len(df_tom))
print("Tomato years:", df_tom['Crop_Year'].value_counts().sort_index().to_dict())
print("Tomato states:", df_tom['State_Name'].value_counts().to_dict())
print("Tomato districts count:", df_tom['District_Name'].nunique())
print("Tomato seasons:", df_tom['Season'].value_counts().to_dict())
print("Tomato Area stats: min =", df_tom['Area'].min(), ", median =", df_tom['Area'].median(), ", max =", df_tom['Area'].max())
print("Tomato Production stats: min =", df_tom['Production'].min(), ", median =", df_tom['Production'].median(), ", max =", df_tom['Production'].max())
tom_yield = df_tom['Production'] / df_tom['Area']
print("Tomato Yield stats (MT/ha): min =", tom_yield.min(), ", median =", tom_yield.median(), ", 95th =", tom_yield.quantile(0.95), ", max =", tom_yield.max())

print("\n" + "="*60)
print("4 & 5. PRODUCTION UNITS & COTTON(LINT) ANALYSIS")
print("="*60)
for c in target_crops:
    sub = df[(df['Crop'] == c) & (df['Area'] > 0) & (df['Production'].notnull())]
    y = sub['Production'] / sub['Area']
    print(f"{c:<15}: count={len(sub)}, Yield (Prod/Area) -> min={y.min():.2f}, 10th={y.quantile(0.10):.2f}, median={y.median():.2f}, mean={y.mean():.2f}, 90th={y.quantile(0.90):.2f}, max={y.max():.2f}")

print("\n" + "="*60)
print("6. ZERO-PRODUCTION RECORDS ANALYSIS")
print("="*60)
zero_prod = df[df['Production'] == 0]
print("Total rows with Production == 0:", len(zero_prod))
print("Zero-production by target crop:")
for c in target_crops:
    sub_c = df[(df['Crop'] == c)]
    zeros_c = (sub_c['Production'] == 0).sum()
    print(f"  {c:<15}: {zeros_c} zeros out of {len(sub_c)} ({zeros_c/len(sub_c)*100:.2f}%)")

print("Zero-production area distribution:")
print("  Area < 1 ha:", (zero_prod['Area'] < 1).sum())
print("  Area 1 - 10 ha:", ((zero_prod['Area'] >= 1) & (zero_prod['Area'] < 10)).sum())
print("  Area 10 - 100 ha:", ((zero_prod['Area'] >= 10) & (zero_prod['Area'] < 100)).sum())
print("  Area 100 - 1000 ha:", ((zero_prod['Area'] >= 100) & (zero_prod['Area'] < 1000)).sum())
print("  Area > 1000 ha:", (zero_prod['Area'] >= 1000).sum())
print("Top states with zero production:")
print(zero_prod['State_Name'].value_counts().head(10).to_dict())
print("Top years with zero production:")
print(zero_prod['Crop_Year'].value_counts().head(10).to_dict())

print("\n" + "="*60)
print("7. MISSING PRODUCTION ANALYSIS")
print("="*60)
null_prod = df[df['Production'].isnull()]
print("Total null production rows:", len(null_prod))
print("Null production by target crop:")
for c in target_crops:
    sub_c = df[(df['Crop'] == c)]
    nulls_c = sub_c['Production'].isnull().sum()
    print(f"  {c:<15}: {nulls_c} nulls out of {len(sub_c)} ({nulls_c/len(sub_c)*100:.2f}%)")
print("Top states with null production:")
print(null_prod['State_Name'].value_counts().head(10).to_dict())
print("Top years with null production:")
print(null_prod['Crop_Year'].value_counts().head(10).to_dict())
