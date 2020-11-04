import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
import math

app = Flask(__name__)
model = pickle.load(open('pd.pkl','rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/', methods=['POST', 'GET'])
def predict():
    int_features  = [float(x) for x in request.form.values()]
    type(int_features)
    final_features = np.array(int_features)
    x=[]
    x.append(final_features)
    

    print(x)
    prediction = model.predict(x)
    output = prediction[0]
    print(output)
    return render_template('index.html',prediction_text="status of parkinson disease: {}".format(math.floor(output)))

if __name__ == '__main__':
    app.run(debug=True)
