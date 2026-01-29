import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# 1. Load Data
df = pd.read_csv("Exam_Score_Prediction.csv")

# 2. Feature Engineering
np.random.seed(42)
df['instagram_hours'] = 10 - df['study_hours'] + np.random.normal(0, 1, len(df))
df['instagram_hours'] = df['instagram_hours'].clip(0, 10)

# Inject Rules
df['exam_score'] = df['exam_score'] - (df['instagram_hours'] * 3)
df['exam_score'] = np.where(df['study_method'].str.contains('Self', case=False, na=False), 
                            df['exam_score'] + 5, 
                            df['exam_score'])
df['exam_score'] = df['exam_score'].clip(0, 100)

# 3. Preprocessing
quality_map = {'poor': 0, 'average': 1, 'good': 2}
df['sleep_quality_num'] = df['sleep_quality'].str.lower().map(quality_map).fillna(1)
access_map = {'yes': 1, 'no': 0}
df['internet_access_num'] = df['internet_access'].str.lower().map(access_map).fillna(1)
df['self_study_mode'] = df['study_method'].apply(lambda x: 1 if 'self' in str(x).lower() else 0)

# 4. Features
features = ['study_hours', 'class_attendance', 'sleep_hours', 'sleep_quality_num', 'internet_access_num', 'self_study_mode', 'instagram_hours']
X = df[features]
y = df['exam_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- MODEL 1: LINEAR REGRESSION ---
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_acc = r2_score(y_test, lr_model.predict(X_test))

# --- MODEL 2: RANDOM FOREST (Optimized for Size) ---
# Reduced n_estimators from 100 to 50 to save 50% space
rf_model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
rf_acc = r2_score(y_test, rf_model.predict(X_test))
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_model.predict(X_test)))

print(f"📊 Linear Regression Accuracy: {lr_acc:.2f}")
print(f"🌲 Random Forest Accuracy:     {rf_acc:.2f}")

# 5. Save with COMPRESSION
# 'compress=3' shrinks the file significantly!
joblib.dump(lr_model, 'counselor_model_lr.pkl', compress=3)
joblib.dump(rf_model, 'counselor_model_rf.pkl', compress=3) # <--- The Magic Fix
joblib.dump(rf_rmse, 'model_rmse.pkl') 

print("💾 Models Compressed & Saved! (File size should now be small enough)")