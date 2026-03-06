from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import os
import numpy as np
import scipy.sparse as sp

app = FastAPI()

templates = Jinja2Templates(directory="templates")

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model", "spam_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "model", "vectorizer.pkl")

model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))


class Message(BaseModel):
    text: str
    url: int
    email: int
    phone: int



@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})



@app.post("/predict")
def predict(data: Message):
    text_vector = vectorizer.transform([data.text])
    extra_features = [[data.url, data.email, data.phone]]
    final_input = sp.hstack((text_vector, extra_features))

    prediction = model.predict(final_input)[0]

    result = "Ham (Safe Message)" if prediction == 0 else "Smishing / Spam Message"

    return {"prediction": result}