from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
model = pickle.load(open('model/rf_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            features = [float(request.form[f]) for f in ['u', 'g', 'r', 'i', 'z']]
            prediction = model.predict([features])[0]
            return render_template('output.html', result=prediction)
        except:
            return "Error in input format"
    return render_template('input.html')

if __name__ == '__main__':
    app.run(debug=True)
