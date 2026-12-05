from fastapi import FastAPI
import joblib
import pandas as pd
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()
model = joblib.load('model.pkl')

class Review(BaseModel):
    title: str = ""
    review_text: str = ""

    division_name: str = 'Unknown'
    department_name: str = 'Unknown'
    class_name: str = 'Unknown'

    age: int
    positive_feedback_count: int

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/predict")
def predict(review: Review):
    text = f"{review.title} {review.review_text}"

    row = pd.DataFrame([{
        'text': text,
        'Age': review.age,
        'Positive Feedback Count': review.positive_feedback_count,
        'Division Name': review.division_name,
        'Department Name': review.department_name,
        'Class Name': review.class_name
    }])
    prob = float(model.predict_proba(row)[0][1])
    return {'recommended': int(prob > 0.5), 'probability': round(prob, 2)}