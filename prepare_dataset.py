import pandas as pd

print("Loading dataset...")

df = pd.read_csv("data/Crimes_in_india_2001-2013.csv")

# Select important features

df = df[
[
'STATE/UT',
'DISTRICT',
'YEAR',
'MURDER',
'ATTEMPT TO MURDER',
'RAPE',
'KIDNAPPING & ABDUCTION',
'DACOITY',
'ROBBERY',
'BURGLARY',
'THEFT',
'RIOTS',
'DOWRY DEATHS',
'TOTAL IPC CRIMES'
]
]

# Rename columns

df.columns = [
'State',
'District',
'Year',
'Murder',
'Attempt_Murder',
'Rape',
'Kidnapping',
'Dacoity',
'Robbery',
'Burglary',
'Theft',
'Riots',
'Dowry_Deaths',
'Total_Crime'
]

# Create crime level

def crime_level(x):

    if x > 5000:
        return "High"

    elif x > 2000:
        return "Medium"

    else:
        return "Low"

df["Crime_Level"] = df["Total_Crime"].apply(crime_level)

# Save clean dataset

df.to_csv("data/crime_clean.csv", index=False)

print("Dataset prepared successfully!")
print(df.head())