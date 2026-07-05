import streamlit as st
import os
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

# Set Page Config with custom icon and wide layout
st.set_page_config(
    page_title="AI Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize Session State Databases & User States
if 'users' not in st.session_state:
    st.session_state.users = {
        "admin": {
            "password": "admin123",
            "name": "K. Swathi",
            "email": "k.swathi@agriculture.org",
            "avatar_url": "https://images.unsplash.com/photo-1534528741775-53994a69daeb?auto=format&fit=crop&q=80&w=100"
        }
    }
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'current_user' not in st.session_state:
    st.session_state.current_user = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Dashboard"
if 'history' not in st.session_state:
    st.session_state.history = []

# Custom CSS for dark sidebar, clean cards, dynamic headers, and responsive tabs
st.markdown("""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
        
        /* Global font styling */
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
            background-color: #f8fafc;
        }

        /* Adjust core padding of Streamlit layout */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
            padding-left: 3rem !important;
            padding-right: 3rem !important;
        }
        
        /* Dark Sidebar Override */
        [data-testid="stSidebar"] {
            background-color: #111315 !important;
            border-right: 1px solid #1f2225;
            padding-top: 10px;
        }
        
        /* Text styling inside Sidebar */
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #94a3b8 !important;
        }

        /* Custom Sidebar navigation button layouts */
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background-color: transparent !important;
            color: #94a3b8 !important;
            border: none !important;
            text-align: left !important;
            display: flex !important;
            justify-content: flex-start !important;
            width: 100% !important;
            font-size: 15px !important;
            font-weight: 500 !important;
            padding: 10px 15px !important;
            border-radius: 8px !important;
            transition: all 0.2s ease;
        }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            color: #ffffff !important;
            background-color: #1e2225 !important;
        }
        
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background-color: #d2f3a6 !important;
            color: #111315 !important;
            border: none !important;
            text-align: left !important;
            display: flex !important;
            justify-content: flex-start !important;
            width: 100% !important;
            font-weight: 600 !important;
            font-size: 15px !important;
            padding: 10px 15px !important;
            border-radius: 8px !important;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05) !important;
        }

        /* Main app section header styling */
        .section-header {
            font-size: 14px;
            font-weight: 600;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-top: 15px;
            margin-bottom: 12px;
        }

        /* Banner title container styling */
        .header-container {
            background: linear-gradient(135deg, #11998e, #38ef7d);
            padding: 24px 30px;
            border-radius: 16px;
            text-align: left;
            color: white;
            box-shadow: 0 8px 20px rgba(17, 153, 142, 0.1);
            margin-bottom: 25px;
        }
        
        .header-title {
            font-size: 30px;
            font-weight: 700;
            margin: 0;
            color: white;
        }
        
        .header-subtitle {
            font-size: 16px;
            font-weight: 500;
            margin-top: 4px;
            color: rgba(255, 255, 255, 0.95);
        }

        /* Prediction Result Cards */
        .result-card {
            background: linear-gradient(135deg, #1f4037, #99f2c8);
            padding: 24px;
            border-radius: 16px;
            text-align: center;
            color: white;
            box-shadow: 0 8px 20px rgba(31, 64, 55, 0.15);
            margin-bottom: 20px;
        }
        
        .result-title {
            font-size: 30px;
            font-weight: 700;
            margin: 0;
            color: #ffffff !important;
            text-transform: capitalize;
        }
        
        .result-confidence {
            font-size: 16px;
            font-weight: 400;
            margin-top: 6px;
            opacity: 0.95;
        }
    </style>
""", unsafe_allow_html=True)

# Path Constants for Model Artifacts
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
ACCURACY_PATH = os.path.join(MODEL_DIR, "accuracy.txt")

# Load model and cache
@st.cache_resource
def load_ml_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(ENCODER_PATH)):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, scaler, encoder

@st.cache_resource
def load_accuracy():
    if os.path.exists(ACCURACY_PATH):
        with open(ACCURACY_PATH, "r") as f:
            return f.read().strip()
    return None

# Load ML components
model, scaler, encoder = load_ml_artifacts()
accuracy = load_accuracy()

# Fertilizer & Agronomic Tips Dictionary
crop_tips = {
    "rice": {
        "tip": "Rice requires high rainfall and flooded soils during growth.",
        "fertilizer": "Urea (for Nitrogen) & Single Super Phosphate (SSP) are highly recommended. Keep water level consistent.",
        "ph_pref": "Slightly acidic to neutral (5.5 - 7.0)."
    },
    "maize": {
        "tip": "Maize is a heavy nitrogen feeder, especially during the vegetative stage.",
        "fertilizer": "NPK 10-26-26 or Ammonium Phosphate. Avoid waterlogging and ensure warm weather.",
        "ph_pref": "Neutral (5.7 - 7.0)."
    },
    "chickpea": {
        "tip": "Chickpea is a legume, fixing its own nitrogen. Avoid heavy nitrogen fertilizers.",
        "fertilizer": "Apply Di-Ammonium Phosphate (DAP) at planting. Needs dry weather and sandy-loam soil.",
        "ph_pref": "Wide range (5.5 - 8.5)."
    },
    "kidneybeans": {
        "tip": "Kidney beans prefer well-drained, moderately damp soils. Excess moisture causes root rot.",
        "fertilizer": "NPK 15-15-15. Limit nitrogen as legumes fix nitrogen naturally.",
        "ph_pref": "Acidic to neutral (5.5 - 6.0)."
    },
    "pigeonpeas": {
        "tip": "Pigeonpeas are highly drought-resistant and thrive in warm, semi-arid regions.",
        "fertilizer": "DAP + Sulphur to promote root nodule development and yield.",
        "ph_pref": "Acidic to neutral (4.5 - 7.5)."
    },
    "mothbeans": {
        "tip": "Mothbeans are extremely drought-hardy and grow well in sandy soils.",
        "fertilizer": "Requires minimal fertilizer; organic compost or low dosage of DAP is sufficient.",
        "ph_pref": "Highly tolerant (3.5 - 10.0)."
    },
    "mungbean": {
        "tip": "Mungbean is a short-duration, warm-season crop requiring dry, warm weather during maturity.",
        "fertilizer": "Single Super Phosphate (SSP) helps increase pod development.",
        "ph_pref": "Neutral (6.2 - 7.2)."
    },
    "blackgram": {
        "tip": "Blackgram thrives in warm temperatures. Too much rainfall at flowering damages the crop.",
        "fertilizer": "SSP and Gypsum (for calcium and sulphur nutrition).",
        "ph_pref": "Neutral (6.5 - 7.5)."
    },
    "lentil": {
        "tip": "Lentils are cool-season crops. They are highly sensitive to waterlogging.",
        "fertilizer": "DAP at the time of sowing. Avoid over-watering.",
        "ph_pref": "Acidic to neutral (5.9 - 6.9)."
    },
    "pomegranate": {
        "tip": "Pomegranates need dry air and high temperature during fruit development for sweetness.",
        "fertilizer": "NPK 19-19-19 and ample organic manure. Do not overwater as fruits might crack.",
        "ph_pref": "Slightly acidic to neutral (5.5 - 7.5)."
    },
    "banana": {
        "tip": "Banana plants are heavy feeders of both Nitrogen and Potassium and require constant moisture.",
        "fertilizer": "Frequent applications of Urea and Muriate of Potash (MOP). Ensure rich organic matter.",
        "ph_pref": "Acidic to neutral (5.5 - 6.5)."
    },
    "mango": {
        "tip": "Mango trees need dry, hot weather during flowering. Avoid wet conditions then.",
        "fertilizer": "Compost + balanced NPK (15-15-15) before flowering. Micronutrients like Zinc are beneficial.",
        "ph_pref": "Slightly acidic (4.5 - 7.0)."
    },
    "grapes": {
        "tip": "Grapes require high potassium for fruit quality, size, and sugar content.",
        "fertilizer": "Muriate of Potash (MOP) and SSP. Ensure trellis systems are in place for aeration.",
        "ph_pref": "Slightly acidic to neutral (5.0 - 7.0)."
    },
    "watermelon": {
        "tip": "Watermelons need high heat and sandy, well-drained soil to accumulate sugars.",
        "fertilizer": "Balanced NPK initially, followed by high Potassium (MOP) during fruiting.",
        "ph_pref": "Neutral (6.0 - 7.0)."
    },
    "muskmelon": {
        "tip": "Muskmelons prefer hot, dry weather and high solar radiation for best flavor.",
        "fertilizer": "Calcium Nitrate (for cell strength) and MOP (for sweetness).",
        "ph_pref": "Neutral (6.0 - 6.8)."
    },
    "apple": {
        "tip": "Apples require cool climates (chilling hours) and well-aerated soils.",
        "fertilizer": "NPK 12-32-16 or specialized fruit fertilizer. Requires micronutrients (Boron, Calcium).",
        "ph_pref": "Slightly acidic (5.5 - 6.5)."
    },
    "orange": {
        "tip": "Oranges need sunny, warm conditions and deep, well-drained soil.",
        "fertilizer": "Citrus-specific NPK (high Nitrogen like 20-10-10) plus Zinc and Iron sprays.",
        "ph_pref": "Neutral (6.0 - 8.0)."
    },
    "papaya": {
        "tip": "Papayas grow rapidly and fruit continuously, needing constant feeding.",
        "fertilizer": "Apply NPK 14-14-14 monthly. Keep soil moist but never waterlogged.",
        "ph_pref": "Neutral (6.5 - 7.0)."
    },
    "coconut": {
        "tip": "Coconuts are highly tolerant of saline environments and require plenty of sunlight.",
        "fertilizer": "Muriate of Potash (MOP) + Epsom Salt + Common Salt (NaCl) to boost health.",
        "ph_pref": "Slightly acidic to neutral (5.5 - 6.5)."
    },
    "cotton": {
        "tip": "Cotton requires warm temperatures, moderate rainfall, and high sun exposure.",
        "fertilizer": "Urea and DAP during growth and flowering stages.",
        "ph_pref": "Neutral to slightly alkaline (5.8 - 8.0)."
    },
    "jute": {
        "tip": "Jute is a fiber crop that thrives in hot, humid climates with heavy rainfall.",
        "fertilizer": "Requires high Nitrogen (Urea) to promote vegetative fiber growth.",
        "ph_pref": "Neutral (6.0 - 8.0)."
    },
    "coffee": {
        "tip": "Coffee thrives in high-altitude, humid, and shaded environments.",
        "fertilizer": "NPK 17-17-17. Requires rich organic compost and slightly acidic soils.",
        "ph_pref": "Acidic to neutral (6.0 - 7.5)."
    }
}

# ================= LOGIN / SIGN UP GATE =================
if not st.session_state.logged_in:
    col_space1, col_card, col_space2 = st.columns([1, 1.4, 1])
    
    with col_card:
        st.markdown("""
            <div style="background-color: white; padding: 28px 32px 10px 32px; border-radius: 20px; border: 1px solid #e2e8f0; margin-top: 50px; box-shadow: 0 4px 20px rgba(0,0,0,0.02);">
                <div style="text-align: center; font-size: 32px; font-weight: 700; color: #1e293b; display: flex; align-items: center; justify-content: center; gap: 8px;">
                    <span style="color: #a3e635;">🌱</span> agri<span style="color: #64748b; font-weight: 400;">cultur</span>
                </div>
                <p style="text-align: center; color: #64748b; font-size: 14px; margin-top: 6px; margin-bottom: 20px;">Intelligent farming recommendation portal</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Tabs for Sign In vs Sign Up
        auth_tab1, auth_tab2 = st.tabs(["🔑 Log In", "📝 Sign Up"])
        
        with auth_tab1:
            login_user = st.text_input("Username", key="login_username")
            login_pass = st.text_input("Password", type="password", key="login_password")
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Log In", type="primary", use_container_width=True, key="login_btn"):
                if login_user in st.session_state.users:
                    if st.session_state.users[login_user]["password"] == login_pass:
                        st.session_state.logged_in = True
                        st.session_state.current_user = login_user
                        st.rerun()
                    else:
                        st.error("❌ Incorrect Password.")
                else:
                    st.error("❌ Username does not exist. Please register first using the Sign Up tab.")
                    
        with auth_tab2:
            reg_name = st.text_input("Full Name", placeholder="e.g. K. Swathi")
            reg_email = st.text_input("Email Address", placeholder="e.g. swathi@example.com")
            reg_username = st.text_input("Choose Username")
            reg_password = st.text_input("Choose Password", type="password")
            
            # Preset avatar selector
            avatar_presets = {
                "Avatar 1 (Woman)": "https://images.unsplash.com/photo-1534528741775-53994a69daeb?auto=format&fit=crop&q=80&w=100",
                "Avatar 2 (Man)": "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?auto=format&fit=crop&q=80&w=100",
                "Avatar 3 (Farmer)": "https://images.unsplash.com/photo-1595273670150-db0a3e368157?auto=format&fit=crop&q=80&w=100"
            }
            selected_preset = st.selectbox("Select Profile Avatar", list(avatar_presets.keys()))
            avatar_url = avatar_presets[selected_preset]
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Sign Up / Register", type="primary", use_container_width=True, key="signup_btn"):
                if not (reg_name and reg_email and reg_username and reg_password):
                    st.error("❌ Please fill out all fields.")
                elif reg_username in st.session_state.users:
                    st.error("❌ Username is already registered.")
                else:
                    st.session_state.users[reg_username] = {
                        "password": reg_password,
                        "name": reg_name,
                        "email": reg_email,
                        "avatar_url": avatar_url
                    }
                    st.success("🎉 Account created successfully! Please log in via the Log In tab.")

        st.markdown("""
            <div style="text-align: center; color: #94a3b8; font-size: 11px; margin-top: 20px; background-color: #f8fafc; padding: 8px; border-radius: 8px; border: 1px dashed #e2e8f0;">
                Default credentials: <strong>admin</strong> / <strong>admin123</strong>
            </div>
        """, unsafe_allow_html=True)

# ================= MAIN APPLICATION VIEW =================
else:
    # Get active user profile
    active_user = st.session_state.users[st.session_state.current_user]
    username = active_user["name"]
    email = active_user["email"]
    avatar_url = active_user["avatar_url"]

    # --- Sidebar Styling & Content ---
    st.sidebar.markdown("""
        <div style="padding: 12px 10px; font-size: 26px; font-weight: 700; color: white; display: flex; align-items: center; gap: 8px; margin-bottom: 25px;">
            <span style="color: #d2f3a6;">🌱</span> agri<span style="color: #94a3b8; font-weight: 400;">cultur</span>
        </div>
    """, unsafe_allow_html=True)

    # Sidebar Navigation Buttons
    nav_dash = "primary" if st.session_state.current_page == "Dashboard" else "secondary"
    nav_history = "primary" if st.session_state.current_page == "History Log" else "secondary"
    
    if st.sidebar.button("📊 Real-time Dashboard", type=nav_dash, use_container_width=True):
        st.session_state.current_page = "Dashboard"
        st.rerun()
        
    if st.sidebar.button("📜 Prediction History", type=nav_history, use_container_width=True):
        st.session_state.current_page = "History Log"
        st.rerun()

    # Spacing and Logout
    st.sidebar.markdown("<div style='height: 400px;'></div>", unsafe_allow_html=True)
    if st.sidebar.button("🚪 Logout", type="secondary", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.session_state.current_page = "Dashboard"
        st.rerun()

    # --- Top Header (Search left, User Details right) ---
    header_col1, header_col2 = st.columns([2, 1.2])

    with header_col1:
        st.text_input(
            label="Search bar",
            placeholder="🔍 Search any of content",
            label_visibility="collapsed",
            key="dashboard_search"
        )

    with header_col2:
        # Display the custom profile card at the right end
        st.markdown(f"""
            <div style="display: flex; align-items: center; justify-content: flex-end; gap: 12px; padding-top: 4px;">
                <div style="text-align: right;">
                    <div style="font-weight: 600; color: #1e293b; font-size: 15px;">{username}</div>
                    <div style="font-size: 12px; color: #64748b;">{email}</div>
                </div>
                <img src="{avatar_url}" style="width: 42px; height: 42px; border-radius: 50%; object-fit: cover; border: 2px solid #d2f3a6; box-shadow: 0 2px 5px rgba(0,0,0,0.1);" />
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin: 15px 0 25px 0; border: 0; border-top: 1px solid #e2e8f0;'>", unsafe_allow_html=True)

    # --- Page Content Rendering ---

    # 1. PAGE: DASHBOARD (REAL-TIME WORKING CLASSIFICATION PAGE)
    if st.session_state.current_page == "Dashboard":
        # Dynamic Header Banner displaying accuracy
        accuracy_display = f"Model Accuracy: {accuracy}%" if accuracy else "Model Accuracy: Not Trained"
        st.markdown(f"""
            <div class="header-container">
                <h1 class="header-title">🌱 Intelligent Crop Recommendation System</h1>
                <p class="header-subtitle">{accuracy_display} (RandomForest Classifier)</p>
            </div>
        """, unsafe_allow_html=True)

        if model is None:
            st.error("❌ Machine Learning artifacts could not be loaded from the `/model` directory.")
            st.info("💡 Please execute the training script by running: `python train_model.py` in your terminal.")
        else:
            # Row 1: Real-time Stats Cards based on prediction logs in this session
            st.markdown("<div class='section-header'>Real-time session summary</div>", unsafe_allow_html=True)
            
            total_predictions = len(st.session_state.history)
            if total_predictions > 0:
                avg_n = np.mean([item["N"] for item in st.session_state.history])
                avg_rainfall = np.mean([item["Rainfall"] for item in st.session_state.history])
            else:
                avg_n = 0.0
                avg_rainfall = 0.0
            
            stat_col1, stat_col2, stat_col3 = st.columns(3)
            with stat_col1:
                st.markdown(f"""
                    <div style="background-color: white; border-radius: 16px; padding: 20px; display: flex; align-items: center; justify-content: space-between; border: 1px solid #f1f5f9; box-shadow: 0 1px 3px rgba(0,0,0,0.01);">
                        <div>
                            <div style="font-size: 13px; font-weight: 600; color: #64748b;">Recommendations</div>
                            <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">Total made this session</div>
                            <div style="font-size: 26px; font-weight: 700; color: #1e293b; margin-top: 10px;">{total_predictions} <span style="font-size: 14px; font-weight: 400; color: #64748b;">Runs</span></div>
                        </div>
                        <div style="position: relative; width: 60px; height: 60px;">
                            <svg width="60" height="60" viewBox="0 0 36 36">
                                <circle r="16" cx="18" cy="18" fill="none" stroke="#f1f5f9" stroke-width="3.5"/>
                                <circle r="16" cx="18" cy="18" fill="none" stroke="#11998e" stroke-width="3.5" stroke-dasharray="100 100" stroke-linecap="round"/>
                                <text x="18" y="20.3" font-family="'Outfit', sans-serif" font-size="8" font-weight="700" text-anchor="middle" fill="#1e293b">100%</text>
                            </svg>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            with stat_col2:
                # Dynamic circle calculation
                n_percentage = min(int((avg_n / 140) * 100), 100)
                st.markdown(f"""
                    <div style="background-color: white; border-radius: 16px; padding: 20px; display: flex; align-items: center; justify-content: space-between; border: 1px solid #f1f5f9; box-shadow: 0 1px 3px rgba(0,0,0,0.01);">
                        <div>
                            <div style="font-size: 13px; font-weight: 600; color: #64748b;">Avg Soil Nitrogen (N)</div>
                            <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">Target soil nutrient</div>
                            <div style="font-size: 26px; font-weight: 700; color: #1e293b; margin-top: 10px;">{avg_n:.1f} <span style="font-size: 14px; font-weight: 400; color: #64748b;">mg/kg</span></div>
                        </div>
                        <div style="position: relative; width: 60px; height: 60px;">
                            <svg width="60" height="60" viewBox="0 0 36 36">
                                <circle r="16" cx="18" cy="18" fill="none" stroke="#f1f5f9" stroke-width="3.5"/>
                                <circle r="16" cx="18" cy="18" fill="none" stroke="#38ef7d" stroke-width="3.5" stroke-dasharray="{n_percentage} 100" stroke-linecap="round"/>
                                <text x="18" y="20.3" font-family="'Outfit', sans-serif" font-size="8" font-weight="700" text-anchor="middle" fill="#1e293b">{n_percentage}%</text>
                            </svg>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            with stat_col3:
                rain_percentage = min(int((avg_rainfall / 300) * 100), 100)
                st.markdown(f"""
                    <div style="background-color: white; border-radius: 16px; padding: 20px; display: flex; align-items: center; justify-content: space-between; border: 1px solid #f1f5f9; box-shadow: 0 1px 3px rgba(0,0,0,0.01);">
                        <div>
                            <div style="font-size: 13px; font-weight: 600; color: #64748b;">Avg Rainfall Input</div>
                            <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">Precipitation levels</div>
                            <div style="font-size: 26px; font-weight: 700; color: #1e293b; margin-top: 10px;">{avg_rainfall:.1f} <span style="font-size: 14px; font-weight: 400; color: #64748b;">mm</span></div>
                        </div>
                        <div style="position: relative; width: 60px; height: 60px;">
                            <svg width="60" height="60" viewBox="0 0 36 36">
                                <circle r="16" cx="18" cy="18" fill="none" stroke="#f1f5f9" stroke-width="3.5"/>
                                <circle r="16" cx="18" cy="18" fill="none" stroke="#a3e635" stroke-width="3.5" stroke-dasharray="{rain_percentage} 100" stroke-linecap="round"/>
                                <text x="18" y="20.3" font-family="'Outfit', sans-serif" font-size="8" font-weight="700" text-anchor="middle" fill="#1e293b">{rain_percentage}%</text>
                            </svg>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            
            # Main prediction columns
            col_input, col_output = st.columns([1, 1.2])

            with col_input:
                st.markdown('<div class="section-header">🧪 Enter Soil Nutrients (NPK) & pH</div>', unsafe_allow_html=True)
                n_input = st.slider("Nitrogen (N) - Soil Nitrogen (mg/kg)", min_value=0, max_value=140, value=50, step=1)
                p_input = st.slider("Phosphorus (P) - Soil Phosphorus (mg/kg)", min_value=5, max_value=145, value=40, step=1)
                k_input = st.slider("Potassium (K) - Soil Potassium (mg/kg)", min_value=5, max_value=205, value=30, step=1)
                ph_input = st.slider("Soil pH Level (3.5 to 10.0)", min_value=3.5, max_value=10.0, value=6.5, step=0.1)

                st.markdown('<div class="section-header">🌦️ Enter Weather Conditions</div>', unsafe_allow_html=True)
                temp_input = st.slider("Temperature (°C)", min_value=10.0, max_value=45.0, value=25.0, step=0.5)
                humidity_input = st.slider("Humidity (%)", min_value=15.0, max_value=100.0, value=60.0, step=1.0)
                rainfall_input = st.slider("Rainfall (mm)", min_value=20.0, max_value=300.0, value=100.0, step=2.0)
                
                predict_clicked = st.button("🔮 Recommend Best Crop", type="primary", use_container_width=True)

            with col_output:
                st.markdown('<div class="section-header">🎯 Prediction Output Results</div>', unsafe_allow_html=True)
                
                # Check if prediction form has been run
                if predict_clicked:
                    # Prepare inputs
                    inputs = np.array([[n_input, p_input, k_input, temp_input, humidity_input, ph_input, rainfall_input]])
                    
                    # Scale inputs
                    scaled_inputs = scaler.transform(inputs)
                    
                    # Predict probabilities
                    probabilities = model.predict_proba(scaled_inputs)[0]
                    
                    # Top prediction
                    recommended_idx = np.argmax(probabilities)
                    recommended_crop = encoder.classes_[recommended_idx]
                    confidence = probabilities[recommended_idx]
                    
                    # Top-3 predictions
                    top3_indices = np.argsort(probabilities)[::-1][:3]
                    top3_crops = encoder.classes_[top3_indices]
                    top3_probs = probabilities[top3_indices]

                    # Append to session history log
                    st.session_state.history.append({
                        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "N": n_input,
                        "P": p_input,
                        "K": k_input,
                        "pH": ph_input,
                        "Temperature": temp_input,
                        "Humidity": humidity_input,
                        "Rainfall": rainfall_input,
                        "Recommended Crop": recommended_crop.upper(),
                        "Confidence": f"{confidence * 100:.2f}%"
                    })

                    # Display outputs
                    st.markdown(f"""
                        <div class="result-card">
                            <p style="margin: 0; font-size: 13px; text-transform: uppercase; letter-spacing: 1.5px; opacity: 0.85;">Best Recommended Crop</p>
                            <h2 class="result-title">{recommended_crop}</h2>
                            <p class="result-confidence">Model Confidence: <strong>{confidence * 100:.2f}%</strong></p>
                        </div>
                    """, unsafe_allow_html=True)

                    # Top 3 Progress indicators
                    for idx, (crop, prob) in enumerate(zip(top3_crops, top3_probs), 1):
                        st.markdown(f"""
                            <div style="background-color: white; border-radius: 12px; padding: 12px 18px; margin-bottom: 12px; border-left: 5px solid #11998e; box-shadow: 0 1px 3px rgba(0,0,0,0.01);">
                                <div style="display: flex; justify-content: space-between; font-weight: 600; color: #1e293b;">
                                    <span style="font-size: 15px; text-transform: capitalize;">{idx}. {crop}</span>
                                    <span style="font-size: 15px; color: #11998e;">{prob * 100:.1f}%</span>
                                </div>
                                <div style="background-color: #e2e8f0; border-radius: 4px; height: 8px; margin-top: 6px; overflow: hidden;">
                                    <div style="background: linear-gradient(90deg, #11998e, #38ef7d); width: {prob * 100}%; height: 100%;"></div>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    # Show agronomic tips
                    st.markdown('<div class="section-header" style="margin-top: 20px;">💡 Crop Management Guide</div>', unsafe_allow_html=True)
                    crop_key = recommended_crop.lower()
                    if crop_key in crop_tips:
                        tip_info = crop_tips[crop_key]
                        st.info(f"**Description:** {tip_info['tip']}")
                        st.success(f"**Fertilizer Tip:** {tip_info['fertilizer']}")
                        st.warning(f"**Soil pH Preferability:** {tip_info['ph_pref']}")
                    else:
                        st.info("No detailed tips available for this crop yet, but ensure regular organic compost addition and balanced watering.")
                
                else:
                    # Default landing state before first prediction
                    st.info("💡 Adjust the sliders on the left to set soil and weather characteristics, then click 'Recommend Best Crop' to run the model prediction in real-time.")
                    st.image("https://images.unsplash.com/photo-1592417817098-8f3d6eb19675?auto=format&fit=crop&q=80&w=600", caption="Soil intelligence recommendation analysis", use_container_width=True)

    # 2. PAGE: HISTORY LOG
    elif st.session_state.current_page == "History Log":
        st.markdown("<div class='section-header'>📜 Crop Recommendation History Log</div>", unsafe_allow_html=True)
        if not st.session_state.history:
            st.info("No recommendations have been made in this session yet. Go to the Dashboard to run recommendations.")
        else:
            # Render dataframe
            history_df = pd.DataFrame(st.session_state.history)
            st.markdown("All crop recommendation inputs and predictions made during the active session:")
            st.dataframe(history_df, use_container_width=True)
            
            # Export session history button
            csv_data = history_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Session History Log (CSV)",
                data=csv_data,
                file_name="crop_recommendation_history.csv",
                mime="text/csv",
                use_container_width=True
            )
