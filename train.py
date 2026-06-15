import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load dataset (Pastikan file diabetes.csv ada di folder flask_yudhis)
df = pd.read_csv('diabetes.csv')

# Pisahkan fitur dan target (Asumsi nama kolom targetnya adalah 'Outcome')
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scalling data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train model menggunakan Decision Tree
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# Simpan model dan scaler ke dalam file .pkl
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))

print("Training selesai! File model.pkl dan scaler.pkl berhasil dibuat.")