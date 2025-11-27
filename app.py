from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model & scaler
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input from form
        PassengerId = int(request.form['PassengerId'])
        Pclass = int(request.form['Pclass'])
        Sex = int(request.form['Sex'])
        Age = float(request.form['Age'])
        SibSp = int(request.form['SibSp'])
        Parch = int(request.form['Parch'])
        Fare = float(request.form['Fare'])
        Embarked = int(request.form['Embarked'])

        # Arrange in array
        data = np.array([[PassengerId, Pclass, Sex, Age, SibSp, Parch, Fare, Embarked]])

        # Scale
        data_scaled = scaler.transform(data)

        # Predict
        prediction = model.predict(data_scaled)[0]

        result = 'Survived' if prediction == 1 else 'Not Survived'

        return render_template('index.html', prediction_text=f"Prediction: {result}")

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)
