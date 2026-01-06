import pandas as pd


df = pd.read_csv('sfpd_2018.csv')

print("Original shape:", df.shape)


df = df[(df['Y'].notnull()) & (df['X'].notnull())]
df = df[(df['Y'] != 0) & (df['X'] != 0)]


df['Date'] = pd.to_datetime(df['Date'], errors='coerce')


cols_to_keep = ['PdId', 'IncidntNum', 'Incident Code', 'Category', 'Descript', 
                'DayOfWeek', 'Date', 'Time', 'PdDistrict', 
                'Resolution', 'Address', 'X', 'Y']
df = df[cols_to_keep]

df = df[df['Date'].notnull()]


df.to_csv('cleaned_sfpd_2018.csv', index=False)

print("Cleaned data saved as 'cleaned_sfpd_2018.csv'")
print("New shape:", df.shape)
