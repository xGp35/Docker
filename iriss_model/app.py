from fastapi import FastAPI
import pickle
import numpy as np
from pydantic import BaseModel

# Load the model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

class InputData(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(data: InputData):
    arr = np.array(data.features).reshape(1, -1)
    pred = model.predict(arr)
    return {"prediction": int(pred[0])}
