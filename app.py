from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('model/loan_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    income = float(request.form['income'])
    education = 1 if request.form['education'] == 'Graduate' else 0
    credit_score = float(request.form['credit_score'])
    employment_map = {'Employed': 0, 'Self-employed': 1, 'Unemployed': 2}
    employment = employment_map[request.form['employment']]

    features = np.array([[age, income, education, credit_score, employment]])
    prediction = model.predict(features)[0]
    result = "✅ Eligible for Loan" if prediction == 1 else "❌ Not Eligible for Loan"

    return render_template('result.html', result=result)

if __name__ == "__main__":
    app.run(debug=True)
