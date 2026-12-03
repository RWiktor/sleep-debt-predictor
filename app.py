from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model_sleep_debt.joblib"

# Kolejność klas taka sama jak przy trenowaniu modelu (indeksy 0-3).
CATEGORIES = ['Optimal Recovery', 'Mild Deficit', 'Moderate Debt', 'Severe Sleep Debt']
CATEGORY_LABELS = {
    'Optimal Recovery': 'Pełna regeneracja',
    'Mild Deficit': 'Niewielki niedobór',
    'Moderate Debt': 'Umiarkowany dług',
    'Severe Sleep Debt': 'Poważny dług senny',
}
CATEGORY_MESSAGES = {
    'Optimal Recovery': (st.success, 'nawyki sprzyjają regeneracji.'),
    'Mild Deficit': (st.info, 'lekko za mało snu.'),
    'Moderate Debt': (st.warning, 'zwróć uwagę na nawyki przed snem.'),
    'Severe Sleep Debt': (st.error, 'warto ograniczyć telefon przed snem.'),
}

# Polskie etykiety opcji; model dostaje oryginalne (angielskie) wartości.
OPTION_LABELS = {
    'Female': 'Kobieta',
    'Male': 'Mężczyzna',
    'Non-Binary': 'Niebinarna',
    'Student': 'Student',
    'Corporate 9-to-5': 'Korporacja (9-17)',
    'Remote Tech': 'Praca zdalna (IT)',
    'Freelance / Creative': 'Freelancer / praca kreatywna',
    'Healthcare / Shift Worker': 'Ochrona zdrowia / praca zmianowa',
    'Morning Lark': 'Skowronek',
    'Intermediate': 'Pośredni',
    'Night Owl': 'Sowa',
    'TikTok / Reels': 'TikTok / Reels',
    'YouTube': 'YouTube',
    'Instagram / Reddit': 'Instagram / Reddit',
    'News / Reading': 'Wiadomości / czytanie',
    'Streaming (Netflix/Hulu)': 'Streaming (Netflix itp.)',
    'Messaging / Chat': 'Komunikatory / czat',
}

# Kodowanie takie samo jak w notatniku (funkcja prepare_features).
CHRONOTYPE_CODES = {'Morning Lark': 0, 'Intermediate': 1, 'Night Owl': 2}
GENDER_CODES = {'Female': 0, 'Male': 1, 'Non-Binary': 2}
OCCUPATION_CODES = {'Student': 0, 'Corporate 9-to-5': 1, 'Remote Tech': 2,
                    'Freelance / Creative': 3, 'Healthcare / Shift Worker': 4}
APP_CODES = {'TikTok / Reels': 0, 'YouTube': 1, 'Instagram / Reddit': 2,
             'News / Reading': 3, 'Streaming (Netflix/Hulu)': 4, 'Messaging / Chat': 5}
ONE_HOT_COLUMNS = ['gender', 'occupation_type', 'primary_bedtime_app']
SCALED_FEATURES = ['age', 'bedtime_phone_minutes', 'screen_brightness_pct',
                   'caffeine_post_5pm_mg', 'physical_activity_min', 'chronotype']
LONG_PHONE_USE_MINUTES = 90


@st.cache_resource
def load_model(path=MODEL_PATH):
    # Słownik z kluczami 'model', 'scaler' i 'columns' (zapisany w notatniku).
    return joblib.load(path)


def predict_proba(features):
    bundle = load_model()
    x = pd.DataFrame([features])
    x['long_phone_use'] = int(features['bedtime_phone_minutes'] > LONG_PHONE_USE_MINUTES)
    x['evening_caffeine'] = int(features['caffeine_post_5pm_mg'] > 0)
    x['chronotype'] = x['chronotype'].map(CHRONOTYPE_CODES)
    x['gender'] = x['gender'].map(GENDER_CODES)
    x['occupation_type'] = x['occupation_type'].map(OCCUPATION_CODES)
    x['primary_bedtime_app'] = x['primary_bedtime_app'].map(APP_CODES)
    x = pd.get_dummies(x, columns=ONE_HOT_COLUMNS, dtype=int)
    x = x.reindex(columns=bundle['columns'], fill_value=0)
    x[SCALED_FEATURES] = bundle['scaler'].transform(x[SCALED_FEATURES])
    return bundle['model'].predict_proba(x)[0]


def show_result(probabilities):
    category = CATEGORIES[int(np.argmax(probabilities))]
    show_message, text = CATEGORY_MESSAGES[category]
    show_message(f"**{CATEGORY_LABELS[category]}** – {text}")

    labels = [CATEGORY_LABELS[c] for c in CATEGORIES]
    chart_data = pd.DataFrame({"Kategoria": labels, "Prawdopodobieństwo (%)": probabilities * 100})
    chart = alt.Chart(chart_data).mark_bar().encode(
        y=alt.Y("Kategoria", sort=labels, title=None),
        x=alt.X("Prawdopodobieństwo (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=["Kategoria", alt.Tooltip("Prawdopodobieństwo (%)", format=".1f")],
    )
    st.altair_chart(chart, width="stretch")

    if category == 'Optimal Recovery':
        st.balloons()


st.set_page_config(page_title="Dług senny")
st.title("Dług senny a telefon przed snem")
st.write("Wpisz swoje nawyki, a model (regresja logistyczna) oceni kategorię długu sennego.")

with st.form("prediction_form"):
    left, right = st.columns(2)
    with left:
        age = st.slider("Wiek", 18, 65, 30)
        gender = st.selectbox("Płeć", list(GENDER_CODES), format_func=OPTION_LABELS.get)
        occupation = st.selectbox("Zajęcie", list(OCCUPATION_CODES), format_func=OPTION_LABELS.get)
        chronotype = st.radio("Chronotyp", list(CHRONOTYPE_CODES), index=1,
                              format_func=OPTION_LABELS.get)
        activity_min = st.slider("Aktywność fizyczna (min/dzień)", 0, 120, 35)
    with right:
        phone_min = st.slider("Telefon w łóżku (min)", 0, 240, 60)
        bedtime_app = st.selectbox("Główna aplikacja przed snem", list(APP_CODES),
                                   format_func=OPTION_LABELS.get)
        brightness_pct = st.slider("Jasność ekranu (%)", 0, 100, 50)
        blue_light_filter = st.checkbox("Filtr światła niebieskiego włączony")
        caffeine_mg = st.slider("Kofeina po 17:00 (mg)", 0, 400, 0)
    submitted = st.form_submit_button("Oceń")

if submitted:
    show_result(predict_proba({
        'age': age,
        'gender': gender,
        'occupation_type': occupation,
        'chronotype': chronotype,
        'bedtime_phone_minutes': phone_min,
        'primary_bedtime_app': bedtime_app,
        'screen_brightness_pct': brightness_pct,
        'blue_light_filter_active': int(blue_light_filter),
        'caffeine_post_5pm_mg': caffeine_mg,
        'physical_activity_min': activity_min,
    }))
