from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('scaler.pkl')

def run_prediction(form_data):
    patient_name = form_data.get('patient_name', '').strip() or "Not Provided"

    male = int(form_data['male'])
    age = float(form_data['age'])
    education = float(form_data['education'])
    current_smoker = int(form_data['currentSmoker'])
    cigs_per_day = float(form_data['cigsPerDay'])
    bp_meds = float(form_data['BPMeds'])
    prevalent_stroke = int(form_data['prevalentStroke'])
    prevalent_hyp = int(form_data['prevalentHyp'])
    diabetes = int(form_data['diabetes'])
    tot_chol = float(form_data['totChol'])
    sys_bp = float(form_data['sysBP'])
    dia_bp = float(form_data['diaBP'])
    bmi = float(form_data['BMI'])
    heart_rate = float(form_data['heartRate'])
    glucose = float(form_data['glucose'])

    # Exact 15 features expected by scaler.pkl
    features = [[
        male, age, education, current_smoker, cigs_per_day,
        bp_meds, prevalent_stroke, prevalent_hyp, diabetes,
        tot_chol, sys_bp, dia_bp, bmi, heart_rate, glucose
    ]]

    columns = [
        'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
        'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
        'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose'
    ]

    input_df = pd.DataFrame(features, columns=columns)
    scaled_data = scaler.transform(input_df)
    prediction = model.predict(scaled_data)[0]

    risk_prob = None
    if hasattr(model, 'predict_proba'):
        risk_prob = round(model.predict_proba(scaled_data)[0][1] * 100, 1)

    if prediction == 1:
        status = "High Risk of Heart Disease Detected"
        message = "Elevated 10-year risk of Coronary Heart Disease. Please consult a cardiologist for a comprehensive medical evaluation."
        risk_class = "high-risk"
    else:
        status = "Low Risk of Heart Disease"
        message = "Low 10-year risk of Coronary Heart Disease based on the submitted clinical parameters. Continue maintaining a healthy lifestyle."
        risk_class = "low-risk"

    patient_summary = {
        "Patient Name": patient_name,
        "Gender": "Male" if male == 1 else "Female",
        "Age": f"{int(age)} Years",
        "Blood Pressure": f"{int(sys_bp)}/{int(dia_bp)} mmHg",
        "Total Cholesterol": f"{tot_chol} mg/dL",
        "Glucose Level": f"{glucose} mg/dL",
        "BMI": f"{bmi} kg/m²",
        "Smoking Status": f"Yes ({int(cigs_per_day)}/day)" if current_smoker == 1 else "No"
    }

    return render_template(
        'result.html',
        patient_name=patient_name,
        status=status,
        message=message,
        risk_class=risk_class,
        risk_prob=risk_prob,
        summary=patient_summary
    )

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        try:
            return run_prediction(request.form)
        except Exception as e:
            return render_template(
                'result.html',
                patient_name="N/A",
                status="Prediction Error",
                message=str(e),
                risk_class="high-risk",
                risk_prob=None,
                summary={}
            )
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        return run_prediction(request.form)
    except Exception as e:
        return render_template(
            'result.html',
            patient_name="N/A",
            status="Prediction Error",
            message=str(e),
            risk_class="high-risk",
            risk_prob=None,
            summary={}
        )

if __name__ == '__main__':
    app.run(debug=True)