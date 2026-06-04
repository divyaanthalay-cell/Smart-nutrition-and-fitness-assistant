import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import os
from openai import OpenAI
from dotenv import load_dotenv
import pyttsx3
from streamlit_mic_recorder import speech_to_text
# ---------------------------
# Load API Key
# ---------------------------

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
)

# -------------------------------------------------------
# Config & constants
# -------------------------------------------------------
st.set_page_config(page_title='Diet & Fitness Recommender', layout='wide')

ACTIVITY_OPTIONS = [
    'Sedentary (little/no exercise)',
    'Lightly active (1-3 days/week)',
    'Moderately active (3-5 days/week)',
    'Very active (6-7 days/week)',
    'Extra active (physical job or 2x training)'
]
GENDER_OPTIONS = ['Male', 'Female']

ACTIVITY_MULTIPLIERS = {
    'Sedentary (little/no exercise)': 1.2,
    'Lightly active (1-3 days/week)': 1.375,
    'Moderately active (3-5 days/week)': 1.55,
    'Very active (6-7 days/week)': 1.725,
    'Extra active (physical job or 2x training)': 1.9
}
def speechtx(x):
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    if voices:
        engine.setProperty('voice', voices[0].id)
    engine.setProperty('rate', 150)
    engine.say(x)
    engine.runAndWait()
def run_speech_input():
    text = speech_to_text(language='en', use_container_width=True, just_once=True, key='STT')
    if text:
        st.session_state["last_voice_input"] = text  # only store, don't append yet


# -------------------------------------------------------
# Utils
# -------------------------------------------------------
def calculate_bmi(weight_kg, height_cm):
    h_m = height_cm / 100.0
    return round(weight_kg / (h_m ** 2), 2)

def bmi_category(bmi):
    if bmi < 18.5: return "Underweight"
    if bmi < 25: return "Normal"
    if bmi < 30: return "Overweight"
    return "Obese"

def bmr_mifflin_stjeor(weight, height, age, gender):
    if gender == 'Male':
        return 10*weight + 6.25*height - 5*age + 5
    else:
        return 10*weight + 6.25*height - 5*age - 161

# -------------------------------------------------------
# Synthetic dataset (stable columns)
# -------------------------------------------------------

def generate_sample_dataset(n=1200, seed=42):
    rng = np.random.default_rng(seed)
    ages = rng.integers(18, 65, size=n)
    genders = rng.choice(GENDER_OPTIONS, size=n, p=[0.48, 0.52])
    heights = np.where(genders == 'Male', rng.normal(175, 8, n), rng.normal(162, 7, n))
    weights = np.where(genders == 'Male', rng.normal(78, 12, n), rng.normal(65, 11, n))
    activity = rng.choice(ACTIVITY_OPTIONS, size=n)
    smoking = rng.choice([0, 1], size=n, p=[0.85, 0.15])
    alcohol = rng.choice([0, 1], size=n, p=[0.7, 0.3])
    sleep_hours = rng.normal(7, 1, n)
    stress_level = np.clip(rng.normal(3, 1, n), 1, 5)

    bmi = weights / ((heights/100) ** 2)
    bmr = np.array([bmr_mifflin_stjeor(w, h, a, g) for w, h, a, g in zip(weights, heights, ages, genders)])
    tdee = np.array([b * ACTIVITY_MULTIPLIERS[a] for b, a in zip(bmr, activity)])
    tdee = tdee + rng.normal(0, 150, n) - smoking*50 + alcohol*40 - (sleep_hours - 7)*20 - (stress_level - 3)*15
    tdee = np.clip(np.round(tdee), 1000, 4500).astype(int)

    df = pd.DataFrame({
        'age': ages,
        'gender': genders,
        'height_cm': np.round(heights, 1),
        'weight_kg': np.round(weights, 1),
        'activity': activity,
        'smoking': smoking,
        'alcohol': alcohol,
        'sleep_hours': np.round(sleep_hours, 1),
        'stress_level': np.round(stress_level, 1),
        'bmi': np.round(bmi, 1),
        'calories': tdee
    })
    return df

# -------------------------------------------------------
# Feature preparation — guarantees same dummy columns
# -------------------------------------------------------
def prepare_features(df_like):
    df2 = df_like.copy()
    df2['activity'] = pd.Categorical(df2['activity'], categories=ACTIVITY_OPTIONS)
    df2['gender'] = pd.Categorical(df2['gender'], categories=GENDER_OPTIONS)
    dummies = pd.get_dummies(df2[['activity', 'gender']], drop_first=False)
    num = df2[['age', 'height_cm', 'weight_kg', 'sleep_hours', 'stress_level', 'smoking', 'alcohol']].astype(float)
    X = pd.concat([num, dummies], axis=1)
    y = df2['calories'] if 'calories' in df2.columns else None
    return X, y

@st.cache_data
def train_models(df):
    df_cluster = df.copy()
    activity_score = {name: i for i, name in enumerate(ACTIVITY_OPTIONS)}
    df_cluster['activity_score'] = df_cluster['activity'].map(activity_score)
    df_cluster['lifestyle_score'] = (
        df_cluster['smoking'] * 1.5 +
        df_cluster['alcohol'] * 1.0 +
        (5 - df_cluster['sleep_hours']) * 0.5 +
        df_cluster['stress_level'] * 0.6
    )
    cluster_features = df_cluster[['bmi', 'activity_score', 'lifestyle_score']]

    clus_scaler = StandardScaler()
    cluster_scaled = clus_scaler.fit_transform(cluster_features)

    kmeans = KMeans(n_clusters=4, random_state=42)
    df_cluster['cluster'] = kmeans.fit_predict(cluster_scaled)

    X, y = prepare_features(df)
    reg_scaler = StandardScaler()
    X_scaled = reg_scaler.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.15, random_state=42)
    reg = LinearRegression()
    reg.fit(X_tr, y_tr)

    y_pred = reg.predict(X_te)
    rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))

    return {
        'kmeans': kmeans,
        'cluster_scaler': clus_scaler,
        'reg': reg,
        'reg_scaler': reg_scaler,
        'feature_cols': X.columns.tolist(),
        'rmse': rmse,
    }

# -------------------------------------------------------
# App
# -------------------------------------------------------

st.title('Personalized Diet & Fitness Recommendation (Clustering + Regression)')
mode = st.radio("Choose Mode:", ["Recommendation", "Chatbot"])

if mode == "Recommendation":    
    with st.sidebar:
        st.header('Enter your details')
        name = st.text_input('Name (optional)')
        age = st.number_input('Age', min_value=10, max_value=100, value=28)
        gender = st.selectbox('Gender', GENDER_OPTIONS)
        height_cm = st.number_input('Height (cm)', min_value=100.0, max_value=230.0, value=170.0, step=0.1)
        weight_kg = st.number_input('Weight (kg)', min_value=30.0, max_value=250.0, value=70.0, step=0.1)
        activity = st.selectbox('Activity level', ACTIVITY_OPTIONS)
        smoking = st.radio('Do you smoke?', ('No', 'Yes'))
        alcohol = st.radio('Regular alcohol use?', ('No', 'Yes'))
        sleep_hours = st.slider('Sleep (hours/night)', 3.0, 10.0, 7.0, 0.1)
        stress_level = st.slider('Stress (1-5)', 1, 5, 3)
        goal = st.selectbox('Goal', ['Weight Loss', 'Maintenance', 'Muscle Gain'])
        run_btn = st.button('Generate Plan')
    
    df = generate_sample_dataset(1200)
    models = train_models(df)
    
    st.markdown('---')
    if run_btn:
        user = {
            'name': name,
            'age': age,
            'gender': gender,
            'height_cm': float(height_cm),
            'weight_kg': float(weight_kg),
            'activity': activity,
            'smoking': 1 if smoking == 'Yes' else 0,
            'alcohol': 1 if alcohol == 'Yes' else 0,
            'sleep_hours': float(sleep_hours),
            'stress_level': float(stress_level)
        }
        df_user = pd.DataFrame([user])
    
        bmi_val = calculate_bmi(user['weight_kg'], user['height_cm'])
        act_score_map = {k: i for i, k in enumerate(ACTIVITY_OPTIONS)}
        user_cluster_feat = np.array([[bmi_val, act_score_map[user['activity']],
                                       user['smoking']*1.5 + user['alcohol']*1.0 + 
                                       (5-user['sleep_hours'])*0.5 + user['stress_level']*0.6]])
        user_cluster_scaled = models['cluster_scaler'].transform(user_cluster_feat)
        cluster_label = int(models['kmeans'].predict(user_cluster_scaled)[0])
    
        X_user, _ = prepare_features(df_user)
        for col in models['feature_cols']:
            if col not in X_user.columns:
                X_user[col] = 0.0
        X_user = X_user[models['feature_cols']]
        X_user_scaled = models['reg_scaler'].transform(X_user)
        predicted_cal = float(models['reg'].predict(X_user_scaled)[0])
    
        if goal == 'Weight Loss': predicted_cal -= 400
        elif goal == 'Muscle Gain': predicted_cal += 300
    
        meal_plans = {
            0: {'name': 'Balanced Moderate', 'tips': 'Oats + milk + fruit; Lean protein + whole grains; Veg-heavy dinners.'},
            1: {'name': 'Calorie Deficit', 'tips': 'High-protein, high-fiber; avoid sugary drinks; watch portions.'},
            2: {'name': 'Protein-Rich (Gain)', 'tips': 'Protein each meal; complex carbs; post-workout snack.'},
            3: {'name': 'Low Impact/Sedentary', 'tips': 'Light meals; lots of veggies; consistent hydration.'}
        }
        workout_plans = {
            0: 'Cardio 30 min + strength 30 min, 3–4x/week',
            1: 'Moderate cardio 45 min + mobility, 4–5x/week',
            2: 'Strength focus (compound lifts) 4x/week',
            3: 'Walking 30–45 min/day + Yoga 3x/week'
        }
        meal_rec = meal_plans.get(cluster_label, meal_plans[0])
        workout_rec = workout_plans.get(cluster_label, workout_plans[0])
    
        c1, c2 = st.columns([1, 2])
        with c1:
            st.subheader('Summary')
            st.write(f"**Name:** {user['name'] or 'N/A'}")
            st.write(f"**Age/Gender:** {user['age']} / {user['gender']}")
            st.write(f"**Height/Weight:** {user['height_cm']} cm / {user['weight_kg']} kg")
            st.write(f"**BMI:** {bmi_val} ({bmi_category(bmi_val)})")
            st.write(f"**Cluster:** {cluster_label} — {meal_rec['name']}")
            st.metric('Estimated Daily Calories', f"{predicted_cal:.0f} kcal")
            st.caption(f"Model RMSE (synthetic data): ~{models['rmse']:.0f} kcal")
    
        with c2:
            st.subheader('Recommendations')
            st.markdown(f"**Meal Plan:** {meal_rec['name']}")
            st.write(meal_rec['tips'])
            st.markdown("**Workout Plan:**")
            st.write(workout_rec)
            fig, ax = plt.subplots()
            sample = df.sample(min(400, len(df)), random_state=42)
            ax.scatter(sample['weight_kg'], sample['calories'], alpha=0.35, label='Population')
            ax.scatter([user['weight_kg']], [predicted_cal], s=120, marker='x', label='You')
            ax.set_xlabel('Weight (kg)')
            ax.set_ylabel('Calories')
            ax.set_title('Calorie Need vs Weight')
            ax.legend()
            st.pyplot(fig)

        # ---------- Save summary for chatbot ----------
        st.session_state["plan_summary"] = f"""
        Name: {user['name'] or 'N/A'}
        Age/Gender: {user['age']} / {user['gender']}
        Height/Weight: {user['height_cm']} cm / {user['weight_kg']} kg
        BMI: {bmi_val} ({bmi_category(bmi_val)})
        Cluster: {cluster_label} — {meal_rec['name']}
        Calories: {predicted_cal:.0f} kcal
        Goal: {goal}

        Meal Plan: {meal_rec['name']}
        Tips: {meal_rec['tips']}

        Workout Plan: {workout_rec}
        """
    
    else:
        st.info('Fill the details on the left and click **Generate Plan**.')
    
    st.caption('Note: Prototype uses synthetic data and is not medical advice.')
    

elif mode == "Chatbot":
    
    st.subheader("🤖 Chat with Fitness Assistant")

    # Initialize session states
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "last_voice_input" not in st.session_state:
        st.session_state["last_voice_input"] = ""

    # Show last plan (if exists)
    if "plan_summary" in st.session_state:
        st.info("📋 Your Last Plan:\n\n" + st.session_state["plan_summary"])

    # -----------------------------
    # Chat container with CSS
    # -----------------------------
    chat_css = """
    <style>
    .chat-container {
        max-height: 450px;
        overflow-y: auto;
        padding: 10px;
        border: 1px solid #ddd;
        border-radius: 12px;
        background: #f9f9f9;
    }
    .chat-bubble {
        padding: 10px 15px;
        border-radius: 18px;
        margin: 6px 0;
        max-width: 75%;
        font-size: 15px;
        line-height: 1.4;
    }
    .user-bubble {
        background: #0084ff;
        color: white;
        margin-left: auto;
        text-align: right;
        border-bottom-right-radius: 4px;
    }
    .assistant-bubble {
        background: #e5e5ea;
        color: black;
        margin-right: auto;
        text-align: left;
        border-bottom-left-radius: 4px;
    }
    </style>
    """
    st.markdown(chat_css, unsafe_allow_html=True)

    # Display chat history inside scrollable div
    chat_html = "<div class='chat-container'>"
    for chat in st.session_state["chat_history"]:
        role_class = "user-bubble" if chat["role"] == "user" else "assistant-bubble"
        chat_html += f"<div class='chat-bubble {role_class}'>{chat['content']}</div>"
    chat_html += "</div>"
    
    st.markdown(chat_html, unsafe_allow_html=True)

    # -----------------------------
    # Input area
    # -----------------------------
    with st.container():
        col1, col2, col3 = st.columns([0.8, 5, 1])
    
        with col1:
            run_speech_input()
    
        # If voice input captured, show it inside the text input
        default_text = st.session_state.get("last_voice_input", "")
        with col2:
            user_input = st.text_input("Ask your question...", key="chatbox", value=default_text, label_visibility="collapsed")
    
        with col3:
            send = st.button("Send", use_container_width=True)
    
    # Auto-send if voice was captured
    auto_send = False
    if st.session_state.get("last_voice_input"):
        auto_send = True
        st.session_state["last_voice_input"] = ""  # clear it once used
    
    # Handle send (button OR auto-send)
    if (send or auto_send) and user_input.strip():
        st.session_state["chat_history"].append({"role": "user", "content": user_input})
    
        if "plan_summary" in st.session_state:
            system_prompt = (
                "You are a helpful fitness assistant. Here is the user's last generated plan:\n\n"
                + st.session_state["plan_summary"]
                + "\n\nAnswer their questions using this context."
            )
        else:
            system_prompt = "You are a helpful fitness assistant. The user has not generated a plan yet."
    
        response = client.chat.completions.create(
            model="meta-llama/llama-3-70b-instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                *st.session_state["chat_history"]
            ]
        )
        reply = response.choices[0].message.content
        st.session_state["chat_history"].append({"role": "assistant", "content": reply})
    
        # 🎧 Speak reply
        speechtx(reply)
    
        st.rerun()
