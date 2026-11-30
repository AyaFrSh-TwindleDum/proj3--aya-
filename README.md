import kagglehub
import numpy as np
import os
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.set_page_config(
    page_title="חיזוי דירוג ספרים | רגרסיה ליניארית",
    page_icon="📚",
    layout="centered",
)


@st.cache_resource
def load_and_train_model():
  # 1. טעינת דאטה
  path = kagglehub.dataset_download(
      "imtkaggleteam/book-recommendation-good-book-api"
  )
  csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
  df = pd.read_csv(os.path.join(path, csv_files[0]), on_bad_lines="skip")
  df.columns = df.columns.str.strip()

  # 2. חלוקה ל-X ו-y
  feature_cols = ["num_pages", "text_reviews_count", "ratings_count"]
  target_col = "average_rating"

  for col in feature_cols + [target_col]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

  data = df[feature_cols + [target_col]].dropna().copy()
  X = data[feature_cols].to_numpy(dtype=float)
  y = data[target_col].to_numpy(dtype=float)

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )

  # 3-4. Baseline + Loss (MSE)
  baseline_mean = float(np.mean(y_train))
  baseline_pred_test = np.full_like(
      y_test, fill_value=baseline_mean, dtype=float
  )
  baseline_mse_test = float(mean_squared_error(y_test, baseline_pred_test))

  # 5. אימון המודל
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  model = LinearRegression()
  model.fit(X_train_scaled, y_train)

  # 6. בדיקת תוצאות
  y_pred_test = model.predict(X_test_scaled)
  model_mse_test = float(mean_squared_error(y_test, y_pred_test))

  return model, scaler, baseline_mse_test, model_mse_test, len(data)


# --- ממשק האתר ---
st.title("📚 חיזוי דירוג ספר באמצעות רגרסיה ליניארית")

st.markdown("""
### מה המודל חוזה ובאילו נתונים הוא משתמש?
האתר מפעיל מודל **רגרסיה ליניארית במספר מאפיינים ($D = 3$)** החוזה את **הדירוג הממוצע של ספר (`average_rating`)** מתוך נתוני Goodreads/Kaggle על בסיס שלושה מאפיינים:
1. **מספר עמודים** (`num_pages`)
2. **מספר דירוגים בטקסט / ביקורות** (`text_reviews_count`)
3. **מספר דירוגים כולל** (`ratings_count`)
""")

with st.spinner("טוען נתונים ומאמן את המודל..."):
  model, scaler, baseline_mse, model_mse, total_books = load_and_train_model()

st.divider()
st.subheader("הזיני את פרטי הספר לקבלת חיזוי")

col1, col2, col3 = st.columns(3)
with col1:
  num_pages = st.number_input(
      "מספר עמודים", min_value=1, max_value=10000, value=320, step=10
  )
with col2:
  text_reviews = st.number_input(
      "דירוגים בטקסט (ביקורות)", min_value=0, max_value=500000, value=120, step=10
  )
with col3:
  ratings_count = st.number_input(
      "מספר דירוגים כולל", min_value=0, max_value=10000000, value=2500, step=100
  )

if st.button("חשב דירוג חזוי ✨", type="primary", use_container_width=True):
  X_input = np.array([[num_pages, text_reviews, ratings_count]], dtype=float)
  X_input_scaled = scaler.transform(X_input)
  pred = float(model.predict(X_input_scaled)[0])

  st.success(f"הדירוג החזוי של הספר הוא: **{pred:.2f}** (מתוך 5)")

st.divider()
with st.expander("📊 מדדי ביצועים והשוואה ל-Baseline"):
  c1, c2, c3 = st.columns(3)
  c1.metric("כמות ספרים בדאטה", f"{total_books:,}")
  c2.metric("Test MSE (המודל שלנו)", f"{model_mse:.5f}")
  c3.metric("Test MSE (Baseline)", f"{baseline_mse:.5f}")
