from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model machine learning dan scaler-nya
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Daftar model untuk ditampilkan di dropdown HTML
model_names = ["Decision Tree"]

@app.route('/')
def index():
    # render_template akan memaksa browser membacanya sebagai halaman web (bukan teks)
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    # Menangkap semua inputan dari form di browser
    features = [
        request.form['Pregnancies'],
        request.form['Glucose'],
        request.form['BloodPressure'],
        request.form['SkinThickness'],
        request.form['Insulin'],
        request.form['BMI'],
        request.form['DiabetesPedigreeFunction'],
        request.form['Age']
    ]
    
    # Konversi data ke angka (float) dan ubah formatnya ke array 2D
    float_features = [float(x) for x in features]
    final_features = [np.array(float_features)]
    
    # Proses scaling agar sesuai dengan saat training
    scaled_features = scaler.transform(final_features)
    
    # Lakukan prediksi
    prediction = model.predict(scaled_features)
    
    # Tentukan output hasil prediksi
    if prediction[0] == 1:
        result = "Diabetic (Terindikasi Diabetes)"
    else:
        result = "Non-Diabetic (Tidak Terindikasi Diabetes)"
        
    return render_template('index.html', prediction=result, model_names=model_names)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)