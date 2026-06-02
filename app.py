from flask import Flask, render_template, request
from chatbot.chatbot import ask_question
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("models/xgb_credit_model.pkl")
# Load dataset for chatbot
df = pd.read_csv("data/raw/application_train.csv")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    try:
        income = float(request.form['income'])
        credit = float(request.form['credit'])
        annuity = float(request.form['annuity'])
        goods_price = float(request.form['goods_price'])

        # Simple input dataframe
        input_data = pd.DataFrame([[
            income,
            credit,
            annuity,
            goods_price
        ]], columns=[
            'AMT_INCOME_TOTAL',
            'AMT_CREDIT',
            'AMT_ANNUITY',
            'AMT_GOODS_PRICE'
        ])

        # Fill missing remaining columns
        for col in model.feature_names_in_:
            if col not in input_data.columns:
                input_data[col] = 0

        input_data = input_data[model.feature_names_in_]

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        result = "High Risk" if prediction == 1 else "Low Risk"

        # Simple explanation logic
        explanation = []

        if credit > 700000:
            explanation.append("Higher credit amount")

        if income > 200000:
            explanation.append("Strong income profile")
        else:
            explanation.append("Moderate income level")

        if annuity > 30000:
            explanation.append("Higher repayment burden")

        if goods_price > 500000:
            explanation.append("High goods value")

        if len(explanation) == 0:
            explanation.append("Balanced financial indicators")

        return render_template(
            'index.html',
            prediction=result,
            probability=round(probability*100,2),
            explanation=explanation
        )

    except Exception as e:
        return str(e)
    
@app.route("/chatbot", methods=["POST"])
def chatbot():

    question = request.form["question"].lower()

    try:

        if "default rate" in question:
            rate = round(df["TARGET"].mean()*100, 2)
            return f"Overall default rate is {rate}%."

        elif "education" in question:
            edu = (
                df.groupby("NAME_EDUCATION_TYPE")["TARGET"]
                .mean()
                .sort_values(ascending=False)
            )

            top = edu.index[0]
            rate = round(edu.iloc[0]*100, 2)

            return f"{top} has the highest default risk at {rate}%."

        elif "income" in question:
            avg_income = round(
                df["AMT_INCOME_TOTAL"].mean(),
                2
            )

            return (
                f"Average customer income is "
                f"{avg_income:,.0f}."
            )

        elif "important feature" in question:
            return (
                "Top model features include "
                "EXT_SOURCE_3, EXT_SOURCE_2 "
                "and AMT_GOODS_PRICE."
            )

        elif "high risk" in question:
            risky = int(df["TARGET"].sum())
            return (
                f"There are {risky:,} "
                f"high-risk customers in the dataset."
            )

        else:
            return (
                "I can answer questions about "
                "default rate, education, income "
                "and high-risk customers."
            )

    except Exception as e:
        return str(e)
if __name__ == "__main__":
    app.run(debug=True)