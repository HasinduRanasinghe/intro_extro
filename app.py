from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()
model = joblib.load('personality_model.pkl')

# Define input data model
class PersonalityInput(BaseModel):
    Time_spent_Alone: float
    Stage_fear: str
    Social_event_attendance: float
    Going_outside: float
    Drained_after_socializing: str
    Friends_circle_size: float
    Post_frequency: float

@app.post("/predict")
async def predict_personality(data: PersonalityInput):
    # Convert input to DataFrame
    input_data = pd.DataFrame([data.dict()])
    # Encode categorical features
    input_data['Stage_fear'] = input_data['Stage_fear'].map({'No': 0, 'Yes': 1})
    input_data['Drained_after_socializing'] = input_data['Drained_after_socializing'].map({'No': 0, 'Yes': 1})
    # Predict
    prediction = model.predict(input_data)[0]
    result = 'Extrovert' if prediction == 0 else 'Introvert'
    return {"personality": result}