import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix
import joblib

print("Mulai membaca dataset...")
# 1. DATA UNDERSTANDING & PREPARATION
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

# Menghapus kolom yang tidak memberikan informasi untuk prediksi (nilai konstan atau ID)
cols_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns=cols_to_drop)

print("Melakukan preprocessing (Encoding & Splitting)...")
# Memisahkan target (Attrition) dan fitur (X)
X = df.drop('Attrition', axis=1)
# Encoding target: Yes = 1, No = 0
y = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)

# Encoding data kategorikal menggunakan One-Hot Encoding
X = pd.get_dummies(X, drop_first=True)

# Menyimpan struktur kolom fitur untuk dipakai di aplikasi (Streamlit) nanti
joblib.dump(X.columns.tolist(), 'model_columns.pkl')

# Membagi data training (80%) dan testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Melakukan standardisasi data...")
# Normalisasi / Standardisasi data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Menyimpan scaler
joblib.dump(scaler, 'scaler.pkl')

# 2. MODELING
print("\nMelatih Model 1: Random Forest...")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)

print("Melatih Model 2: Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

# 3. EVALUATION
def evaluate_model(model, name):
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n--- Hasil Evaluasi {name} ---")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Confusion Matrix:\n{cm}")

evaluate_model(rf_model, "Random Forest")
evaluate_model(lr_model, "Logistic Regression")

# Menyimpan model untuk deployment aplikasi
joblib.dump(rf_model, 'rf_model.pkl')
joblib.dump(lr_model, 'lr_model.pkl')

print("\n[SUKSES] Model, Scaler, dan struktur kolom berhasil disimpan ke dalam folder!")