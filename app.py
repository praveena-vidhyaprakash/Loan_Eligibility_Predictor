from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and encoders
model = joblib.load("loan_rf_model.pkl")
encoders = joblib.load("label_encoders.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        try:
            form_data = {
                'Gender': encoders['Gender'].transform([request.form['gender']])[0],
                'Married': encoders['Married'].transform([request.form['married']])[0],
                'Dependents': encoders['Dependents'].transform([request.form['dependents']])[0],
                'Education': encoders['Education'].transform([request.form['education']])[0],
                'Self_Employed': encoders['Self_Employed'].transform([request.form['self_employed']])[0],
                'ApplicantIncome': float(request.form['applicant_income']),
                'CoapplicantIncome': float(request.form['coapplicant_income']),
                'LoanAmount': float(request.form['loan_amount']),
                'Loan_Amount_Term': float(request.form['loan_term']),
                'Credit_History': float(request.form['credit_history']),
                'Property_Area': encoders['Property_Area'].transform([request.form['property_area']])[0]
            }

            df = pd.DataFrame([form_data])
            pred = model.predict(df)[0]
            prob = model.predict_proba(df)[0][pred]
            result = encoders['Loan_Status'].inverse_transform([pred])[0]

            prediction = "Approved ✅" if result == "Y" else "Rejected ❌"
            confidence = f"{prob:.2%}"
        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)

