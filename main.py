from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Iris Prediction Service")

# Load model
model = joblib.load("iris_model.pkl")

# Input schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "Iris microservice is running."}

@app.post("/predict")
def predict(input: IrisInput):
    data = [[
        input.sepal_length,
        input.sepal_width,
        input.petal_length,
        input.petal_width
    ]]
    prediction = model.predict(data)[0]
    return {"prediction": int(prediction)}
