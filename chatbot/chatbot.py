import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/application_train.csv")


def ask_question(question):

    q = question.lower()

    if "average income" in q:
        avg_income = df["AMT_INCOME_TOTAL"].mean()
        return f"Average income is ₹{avg_income:,.0f}"

    elif "default rate" in q and "education" in q:
        result = (
            df.groupby("NAME_EDUCATION_TYPE")["TARGET"]
            .mean()
            .sort_values()
        )
        return result.to_string()

    elif "cash loan" in q:
        count = (df["NAME_CONTRACT_TYPE"] == "Cash loans").sum()
        return f"Cash loan applicants: {count}"

    elif "average credit" in q:
        avg_credit = df["AMT_CREDIT"].mean()
        return f"Average credit amount is ₹{avg_credit:,.0f}"

    elif "highest risk occupation" in q:
        risk = (
            df.groupby("OCCUPATION_TYPE")["TARGET"]
            .mean()
            .sort_values(ascending=False)
        )
        return risk.head(5).to_string()

    else:
        return "Sorry, I don't understand that question yet."