import gradio as gr

import pickle

import numpy as np

model=pickle.load(open('slrmodel.pkl', 'rb')) #loading the reg model

scaler=pickle.load(open('scaler.pkl', 'rb')) #loading the scaler model

def predict_icecream_sales(month_avg_temp):
    scaled_input = scaler.transform(np.array(month_avg_temp).reshape(1,-1))
    return model.predict(scaled_input)[0][0].astype(int)

# demo=gr. Interface(

# fn=predict_icecream_sales,

# inputs=["number"],

# Sales_unit_needed=["number"],

# title="Ice Cream Sales (Unit) Prediction based on Temp (Cel)"
# )

demo = gr.Interface(
    fn=predict_icecream_sales,
    inputs=gr.Number(label="Average Monthly Temperature (°C)"),
    outputs=gr.Number(label="📊 Sales Units Needed"),  # Changed here
    title="🍦 Ice Cream Sales Predictor",
    description="Predict how many ice cream units need to be stocked based on temperature"
)

demo.launch()