import pandas as pd
import joblib
import numpy as np

# Load model and encoders
model = joblib.load("predictor_model.pkl")
le_day = joblib.load("le_day.pkl")
le_district = joblib.load("le_district.pkl")
le_category = joblib.load("le_category.pkl")

def predict_crime_category_with_score(day, hour, district):
    try:
        # Encode inputs
        day_enc = le_day.transform([day])[0]
        district_enc = le_district.transform([district])[0]

        input_df = pd.DataFrame([[day_enc, hour, district_enc]],
                                columns=["DayOfWeek_enc", "Hour", "PdDistrict_enc"])

        # Predict label and probabilities
        pred_encoded = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        predicted_label = le_category.inverse_transform([pred_encoded])[0]

        # Prepare readable probability scores
        class_names = le_category.inverse_transform(np.arange(len(probabilities)))
        scores = dict(zip(class_names, map(lambda x: round(x, 3), probabilities)))

        return predicted_label, scores

    except Exception as e:
        return f"Error: {str(e)}", {}
