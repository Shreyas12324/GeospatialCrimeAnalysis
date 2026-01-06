import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load the dataset
df = pd.read_csv("sfpd_2018.csv")

# Select features
df = df[["DayOfWeek", "Time", "PdDistrict", "Category"]].dropna()

# Convert time to hour
df["Hour"] = pd.to_datetime(df["Time"], format='%H:%M', errors='coerce').dt.hour
df = df.dropna(subset=["Hour"]) 

# Encode categorical variables
le_day = LabelEncoder()
le_district = LabelEncoder()
le_category = LabelEncoder()

df["DayOfWeek_enc"] = le_day.fit_transform(df["DayOfWeek"])
df["PdDistrict_enc"] = le_district.fit_transform(df["PdDistrict"])
df["Category_enc"] = le_category.fit_transform(df["Category"])

# Features and target
X = df[["DayOfWeek_enc", "Hour", "PdDistrict_enc"]]
y = df["Category_enc"]

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and encoders
joblib.dump(model, "predictor_model.pkl")
joblib.dump(le_day, "le_day.pkl")
joblib.dump(le_district, "le_district.pkl")
joblib.dump(le_category, "le_category.pkl")

print("Model training complete. Files saved.")


# Predictions on test set
y_pred = model.predict(X_test)

# 1. Accuracy
#accuracy = accuracy_score(y_test, y_pred)
#print(f" Accuracy: {accuracy:.4f}")

# 2. Precision, Recall, F1
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le_category.classes_, zero_division=0))


# 3. Confusion Matrix (optional)
conf_matrix = confusion_matrix(y_test, y_pred)
print("\n🔢 Confusion Matrix:")
print(conf_matrix)

