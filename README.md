import os
import kagglehub
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Book Rating Predictor & Game",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CUSTOM STYLING (HIGH CONTRAST DARK THEME)
# ==========================================
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0e14;
        color: #ffffff;
        font-family: 'Inter', -apple-system, sans-serif;
    }

    .main-title {
        color: #f6ad55;
        font-weight: 900;
        font-size: 2.4rem;
        text-align: center;
        letter-spacing: -0.5px;
        margin-top: 10px;
    }
    .sub-title {
        color: #e2e8f0;
        font-weight: 600;
        font-size: 1.05rem;
        text-align: center;
        margin-bottom: 1.8rem;
    }

    .result-banner {
        background: linear-gradient(135deg, #1a202c 0%, #2d3748 100%);
        border: 2px solid #f6ad55;
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        box-shadow: 0 0 20px rgba(246, 173, 85, 0.25);
        margin-top: 15px;
    }
    .result-score {
        font-size: 3.6rem;
        font-weight: 900;
        color: #f6ad55;
        margin: 10px 0;
    }

    .game-card {
        background-color: #151923;
        border: 1px solid #4a5568;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
        color: #ffffff;
    }

    [data-testid="stSidebar"] {
        background-color: #11141d !important;
        border-right: 1px solid #4a5568;
    }
    .sidebar-header {
        color: #f6ad55;
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 14px;
        margin-bottom: 8px;
    }

    p, span, label, div {
        color: #edf2f7;
    }

    .footer-text {
        color: #cbd5e0;
        font-size: 0.9rem;
        font-weight: 500;
        text-align: center;
        margin-top: 40px;
    }
    </style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# DATA LOADING & MODEL TRAINING
# ==========================================
@st.cache_data
def load_clean_books():
  path = kagglehub.dataset_download(
      "imtkaggleteam/book-recommendation-good-book-api"
  )
  csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
  df = pd.read_csv(os.path.join(path, csv_files[0]), on_bad_lines="skip")
  df.columns = df.columns.str.strip()

  feature_cols = ["num_pages", "text_reviews_count", "ratings_count"]
  target_col = "average_rating"

  for col in feature_cols + [target_col]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

  clean_df = df.dropna(subset=feature_cols + [target_col]).copy()
  clean_df = clean_df[
      (clean_df["num_pages"] > 0)
      & (clean_df["average_rating"] >= 1.0)
      & (clean_df["average_rating"] <= 5.0)
  ]
  return clean_df, feature_cols, target_col


@st.cache_resource
def train_model_from_data():
  clean_df, feature_cols, target_col = load_clean_books()

  X = clean_df[feature_cols].to_numpy(dtype=float)
  y = clean_df[target_col].to_numpy(dtype=float)

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )

  baseline_mean = float(np.mean(y_train))
  baseline_pred_test = np.full_like(
      y_test, fill_value=baseline_mean, dtype=float
  )
  baseline_mse = float(mean_squared_error(y_test, baseline_pred_test))

  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  model = LinearRegression()
  model.fit(X_train_scaled, y_train)

  y_pred_test = model.predict(X_test_scaled)
  model_mse = float(mean_squared_error(y_test, y_pred_test))

  # בחירת 5 ספרים מגוונים למשחק מתוך סט הבדיקה
  sample_df = clean_df.sample(n=min(5, len(clean_df)), random_state=42)
  game_books = []
  title_col = "title" if "title" in sample_df.columns else None
  for idx, row in sample_df.iterrows():
    book_title = (
        str(row[title_col])[:45] if title_col else f"ספר #{int(idx)}"
    )
    game_books.append({
        "title": book_title,
        "pages": int(row["num_pages"]),
        "reviews": int(row["text_reviews_count"]),
        "ratings": int(row["ratings_count"]),
        "real_rating": round(float(row[target_col]), 2),
    })

  return model, scaler, baseline_mse, model_mse, len(clean_df), game_books


with st.spinner("טוען נתוני ספרים ומאמן את המודל..."):
  model, scaler, baseline_mse, model_mse, total_books, game_dataset = (
      train_model_from_data()
  )


def predict_rating(pages, reviews, ratings):
  X_in = np.array([[pages, reviews, ratings]], dtype=float)
  X_in_scaled = scaler.transform(X_in)
  pred = float(model.predict(X_in_scaled)[0])
  return round(float(np.clip(pred, 1.0, 5.0)), 2)


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
  st.title("📚 רגרסיה ליניארית (D=3)")

  st.markdown(
      '<div class="sidebar-header">🎯 מה המודל חוזה ובאילו נתונים?</div>',
      unsafe_allow_html=True,
  )
  st.markdown("""
    * **יעד ($y$):** דירוג ממוצע (`average_rating`)  
    * **מאפיין 1 ($x_1$):** מספר עמודים (`num_pages`)  
    * **מאפיין 2 ($x_2$):** ביקורות בטקסט (`text_reviews_count`)  
    * **מאפיין 3 ($x_3$):** סך דירוגים (`ratings_count`)
    """)

  st.divider()

  st.markdown(
      '<div class="sidebar-header">📉 השוואת MSE מול Baseline</div>',
      unsafe_allow_html=True,
  )
  diff_pct = (
      ((model_mse - baseline_mse) / baseline_mse) * 100
      if baseline_mse
      else 0.0
  )
  c1, c2 = st.columns(2)
  c1.metric("Baseline MSE", f"{baseline_mse:.4f}")
  c2.metric("Model MSE", f"{model_mse:.4f}", delta=f"{diff_pct:.1f}%")

  st.divider()

  st.markdown(
      '<div class="sidebar-header">📐 מודל רגרסיה ליניארית</div>',
      unsafe_allow_html=True,
  )
  st.latex(r"\hat{y} = w_1 \tilde{x}_1 + w_2 \tilde{x}_2 + w_3 \tilde{x}_3 + b")
  st.caption(
      f"מספר ספרים בנתונים הנקיים: {total_books:,} | Bias: {model.intercept_:.3f}"
  )


# ==========================================
# MAIN PAGE
# ==========================================
st.markdown(
    '<div class="main-title">📚 Book Rating Predictor</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">חיזוי דירוג ספר באמצעות מודל רגרסיה ליניארית ב-3 מאפיינים</div>',
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(
    ["🔮 חיזוי בלייב (Predictor)", "🎮 משחק נגד המודל (Game)"]
)

with tab1:
  _, center_col, _ = st.columns([1, 2, 1])
  with center_col:
    pages_in = st.number_input(
        "מספר עמודים (num_pages):",
        min_value=1,
        max_value=5000,
        value=320,
        step=10,
    )
    reviews_in = st.number_input(
        "מספר ביקורות בטקסט (text_reviews_count):",
        min_value=0,
        max_value=500000,
        value=150,
        step=10,
    )
    ratings_in = st.number_input(
        "מספר דירוגים כולל (ratings_count):",
        min_value=0,
        max_value=10000000,
        value=5000,
        step=100,
    )

    pred_val = predict_rating(pages_in, reviews_in, ratings_in)

    st.markdown(
        f"""
        <div class="result-banner">
            <div style="font-size: 1.15rem; color: #ffffff; font-weight: 700;">
                דירוג מנובא עבור ספר עם {pages_in} עמודים, {reviews_in:,} ביקורות ו-{ratings_in:,} דירוגים
            </div>
            <div class="result-score">{pred_val:.2f} <span style="font-size: 1.9rem; color: #cbd5e0;">/ 5.0</span></div>
            <div style="font-size: 0.9rem; color: #63b3ed;">
                מודל רגרסיה ליניארית לאחר StandardScaler • Test MSE: {model_mse:.4f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab2:
  if "book_game_started" not in st.session_state:
    st.session_state.book_game_started = False
    st.session_state.book_round = 0
    st.session_state.book_user_pts = 0
    st.session_state.book_model_pts = 0
    st.session_state.book_history = []

  def reset_book_game():
    st.session_state.book_game_started = True
    st.session_state.book_round = 0
    st.session_state.book_user_pts = 0
    st.session_state.book_model_pts = 0
    st.session_state.book_history = []

  if not st.session_state.book_game_started:
    st.markdown(
        """
        <div class="game-card">
            <h4 style="color: #f6ad55;">🎮 נצח את המודל — 5 סיבובים של ספרים אמ
