import os
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
import joblib
from PIL import Image
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from fpdf import FPDF

# Page Configuration
st.set_page_config(page_title="AI Brain Tumor Clinical Suite", layout="wide")

# --- 1. DOCTOR AUTHENTICATION (LOGIN SYSTEM) ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("AI Brain Tumor Clinical Decision Support Suite")
    st.subheader("Authorized Medical Personnel Login")
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("Doctor / Admin Username", value="admin")
            password = st.text_input("Password", type="password", value="1234")
            submit_login = st.form_submit_button("Login to Clinical Dashboard", type="primary")
            if submit_login:
                if username == "admin" and password == "1234":
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid credentials! Default: admin / 1234")
    st.stop()

# Sidebar Logout & Info
with st.sidebar:
    st.success("Logged in as: Dr. Admin")
    if st.button("Logout"):
        st.session_state.authenticated = False
        st.rerun()
    st.divider()
    st.info("**System Capabilities:**\n- Multi-Class MRI CNN\n- Grad-CAM Explainable AI\n- Area & Stage Estimation\n- Bilingual (EN/UR) Guidance\n- Treatment Progress Tracker\n- Pakistan Hospital Locator")

# Initialize SQLite Database
os.makedirs("database", exist_ok=True)
os.makedirs("reports", exist_ok=True)
DB_PATH = "database/patients_history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS patient_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            patient_name TEXT,
            age INTEGER,
            gender TEXT,
            blood_group TEXT,
            city TEXT,
            medical_history TEXT,
            tumor_status TEXT,
            tumor_type TEXT,
            confidence REAL,
            tumor_area_mm2 REAL,
            tumor_stage TEXT,
            risk_level TEXT,
            treatability TEXT,
            duration_months INTEGER,
            govt_cost INTEGER,
            pvt_cost INTEGER
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Load Models
@st.cache_resource
def load_models():
    mri_model = tf.keras.models.load_model("models/brain_tumor_mri_model.keras")
    class_indices = joblib.load("models/class_indices.pkl")
    clinical_bundle = joblib.load("models/clinical_models.pkl")
    inv_class_indices = {v: k for k, v in class_indices.items()}
    return mri_model, inv_class_indices, clinical_bundle

# --- 2. GRAD-CAM EXPLAINABLE AI & AREA ESTIMATION ---
def generate_gradcam_and_metrics(img_pil, model, pred_idx, tumor_type):
    img_resized = img_pil.resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    # Find last convolutional layer dynamically
    last_conv_layer_name = None
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            last_conv_layer_name = layer.name
            break

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch)
        loss = predictions[:, pred_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    # Overlay heatmap on original image
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed_img = cv2.addWeighted(np.uint8(img_array * 255), 0.6, heatmap_colored, 0.4, 0)

    # Estimate Tumor Area (mm^2) and Stage
    if tumor_type == "notumor":
        area_mm2 = 0.0
        stage = "Stage 0 (Normal / Healthy)"
    else:
        active_pixels = np.sum(heatmap_resized > 0.55)
        area_mm2 = round(float(active_pixels * 0.45), 1)
        if area_mm2 < 350:
            stage = "Stage I (Early / Localized)"
        elif area_mm2 < 850:
            stage = "Stage II (Moderate Growth)"
        else:
            stage = "Stage III / IV (Advanced / Large Mass)"

    return Image.fromarray(superimposed_img), area_mm2, stage

# --- 3. BILINGUAL KNOWLEDGE BASE & PAKISTAN HOSPITALS ---
MEDICAL_ADVICE = {
    "notumor": {
        "damage": "No abnormal mass detected. Brain tissue structure appears normal.",
        "treatability": "No Tumor Treatment Required (Healthy)",
        "medicines": "No cancer medication needed. Mild analgesics (Paracetamol) only for routine headache.",
        "precautions": "Avoid excessive screen time, dehydration, and sleep deprivation.",
        "beneficial": "Balanced diet, hydration, walnuts, leafy greens, and regular sleep.",
        "urdu_summary": "رپورٹ نارمل ہے: دماغ میں کسی ٹیومر کے آثار نہیں پائے گئے۔ کسی کینسر کے علاج کی ضرورت نہیں۔ پانی زیادہ پئیں، نیند پوری کریں اور متوازن غذا استعمال کریں۔"
    },
    "meningioma": {
        "damage": "Usually benign (slow-growing) tumor on brain membranes; can press on nerves causing headaches or vision issues.",
        "treatability": "Highly Curable (90%+ success via surgical removal or radiosurgery)",
        "medicines": "1. Corticosteroids (Dexamethasone) for swelling.\n2. Anti-epileptics (Levetiracetam) to prevent seizures.",
        "precautions": "Avoid smoking, sugary/processed foods, heavy lifting, and unprescribed painkillers.",
        "beneficial": "Turmeric, green tea, berries, broccoli, spinach, olive oil, and light walking.",
        "urdu_summary": "تشخیص: میننجیوما (Meningioma) - یہ عموماً سست رفتار اور قابلِ علاج ٹیومر ہے۔ سوجن کم کرنے والی اور دوروں سے بچاؤ کی ادویات کے ساتھ سرجری سے مکمل علاج ممکن ہے۔ چینی، تلی ہوئی اشیاء اور سگریٹ نوشی سے سخت پرہیز کریں۔ ہلدی، سبز چائے، پالک اور اخروٹ مفید ہیں۔"
    },
    "pituitary": {
        "damage": "Affects pituitary gland at brain base; disrupts hormones and can press on optic nerves causing vision loss.",
        "treatability": "Curable / Highly Manageable (Endoscopic surgery & hormone therapy)",
        "medicines": "1. Dopamine agonists (Cabergoline / Bromocriptine).\n2. Hormone replacement therapy as needed.",
        "precautions": "Avoid high-salt foods, refined sugars, excess caffeine, and irregular sleep.",
        "beneficial": "Iodine/selenium-rich foods, lean proteins, whole grains, and regular endocrine checkups.",
        "urdu_summary": "تشخیص: پٹیوٹری ٹیومر (Pituitary) - یہ دماغ کے نچلے حصے میں ہارمونز اور بینائی کو متاثر کر سکتا ہے۔ ادویات اور جدید اینڈوسکوپک سرجری سے اس کا کامیاب علاج ممکن ہے۔ نمک، چینی اور کیفین سے پرہیز کریں۔"
    },
    "glioma": {
        "damage": "Aggressive / malignant tumor in glial cells; can infiltrate healthy brain tissue and increase intracranial pressure.",
        "treatability": "Complex / Manageable (Requires Surgery + Radiation + Chemotherapy)",
        "medicines": "1. Chemotherapy (Temozolomide - TMZ).\n2. Corticosteroids (Dexamethasone).\n3. Anti-seizure drugs (Levetiracetam).",
        "precautions": "Strictly avoid tobacco, alcohol, high-sugar processed foods, and skipping prescribed doses.",
        "beneficial": "Low-glycemic nutrient-dense meals, broccoli, cauliflower, walnuts, olive oil, and rehab therapy.",
        "urdu_summary": "تشخیص: گلیوما (Glioma) - یہ ایک تیزی سے پھیلنے والا اور حساس ٹیومر ہے جس کے لیے فوری نیورو سرجن سے رجوع اور سرجری، ریڈی ایشن اور کیموتھراپی ضروری ہے۔ تمباکو، چینی اور بازاری کھانوں سے مکمل پرہیز کریں۔"
    }
}

PAKISTAN_HOSPITALS = {
    "Lahore": [
        "Punjab Institute of Neurosciences (PINS), Lahore General Hospital (Govt)",
        "Shaukat Khanum Memorial Cancer Hospital & Research Centre (Trust / Specialized)",
        "INMOL Cancer Hospital, Lahore (Govt / PAEC)",
        "Doctors Hospital & Medical Center, Johar Town (Private)"
    ],
    "Islamabad / Rawalpindi": [
        "Pakistan Institute of Medical Sciences (PIMS) - Neuro Dept, Islamabad (Govt)",
        "NORI Cancer Hospital, Islamabad (Govt / PAEC)",
        "Shifa International Hospital, H-8 Islamabad (Private)",
        "Armed Forces Institute of Neurosciences (AFIN), Rawalpindi"
    ],
    "Sargodha / Faisalabad": [
        "DHQ Teaching Hospital Sargodha - Neurosurgery Unit (Govt)",
        "PINUM Cancer Hospital, Faisalabad (Govt / PAEC)",
        "Allied Hospital Faisalabad - Neurosurgery Dept (Govt)",
        "Mubarak Medical Complex, Sargodha (Private)"
    ],
    "Karachi": [
        "Jinnah Postgraduate Medical Centre (JPMC) - CyberKnife & Neuro (Govt / Free)",
        "Aga Khan University Hospital (AKUH), Stadium Road (Private)",
        "KIRAN Cancer Hospital, Karachi (Govt / PAEC)"
    ],
    "Multan / Bahawalpur": [
        "Nishtar Hospital Multan - Neurosurgery Dept (Govt)",
        "MINAR Cancer Hospital, Multan (Govt / PAEC)",
        "Victoria Hospital Bahawalpur (Govt)"
    ]
}

# Helper to sanitize text for FPDF (prevents any latin-1 encoding crash)
def clean_pdf_text(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")

# PDF Report Generator
def generate_pdf_report(patient_info, diagnosis_info, advice_info, hospitals_list):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, clean_pdf_text("AI Brain Tumor Clinical Diagnosis & Staging Report"), ln=True, align="C")
    pdf.set_font("Arial", "I", 10)
    pdf.cell(0, 7, clean_pdf_text(f"Generated on: {diagnosis_info['date']}  |  City: {patient_info['city']}"), ln=True, align="C")
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "1. Patient Demographics & Clinical History", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, clean_pdf_text(f"Name: {patient_info['name']} | Age: {patient_info['age']} yrs | Gender: {patient_info['gender']} | Blood: {patient_info['blood']}"), ln=True)
    pdf.multi_cell(0, 6, clean_pdf_text(f"Medical History: {patient_info['history']}"))
    pdf.ln(3)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "2. AI Diagnostic, Staging & Cost Assessment", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, clean_pdf_text(f"Status: {diagnosis_info['status']} ({diagnosis_info['tumor_type'].upper()}) - Confidence: {diagnosis_info['confidence']:.2f}%"), ln=True)
    pdf.cell(0, 6, clean_pdf_text(f"Estimated Tumor Area: {diagnosis_info['area']} mm^2  |  Estimated Stage: {diagnosis_info['stage']}"), ln=True)
    pdf.cell(0, 6, clean_pdf_text(f"Risk Level: {diagnosis_info['risk']}  |  Treatment Feasibility: {advice_info['treatability']}"), ln=True)
    pdf.cell(0, 6, clean_pdf_text(f"Recovery Duration: {diagnosis_info['duration']} Months"), ln=True)
    pdf.cell(0, 6, clean_pdf_text(f"Estimated Expense (PKR): Govt: {diagnosis_info['govt_cost']:,} | Private: {diagnosis_info['pvt_cost']:,}"), ln=True)
    pdf.ln(3)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "3. Clinical Impact, Medication & Lifestyle Plan", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 6, clean_pdf_text(f"Neurological Impact: {advice_info['damage']}"))
    pdf.multi_cell(0, 6, clean_pdf_text(f"Medication Categories:\n{advice_info['medicines']}"))
    pdf.multi_cell(0, 6, clean_pdf_text(f"Precautions: {advice_info['precautions']}"))
    pdf.multi_cell(0, 6, clean_pdf_text(f"Beneficial Diet: {advice_info['beneficial']}"))
    pdf.ln(3)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, clean_pdf_text(f"4. Recommended Neurosurgery & Oncology Centers ({patient_info['city']})"), ln=True)
    pdf.set_font("Arial", "", 10)
    for h in hospitals_list:
        pdf.cell(0, 6, clean_pdf_text(f"- {h}"), ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "I", 9)
    pdf.multi_cell(0, 5, "Disclaimer: Academic AI Clinical Decision Support output. Always consult a qualified Neurosurgeon or Oncologist before medical intervention.")

    filename = f"reports/Report_{patient_info['name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(filename)
    return filename

# --- MAIN UI TABS ---
st.title("AI-Based Brain Tumor Clinical Suite (Explainable AI & Staging)")

tab1, tab2, tab3 = st.tabs([
    "1. New Patient Diagnosis & Grad-CAM",
    "2. Treatment Progress Tracker (Before vs After)",
    "3. Patient Database & Analytics"
])

# ==================== TAB 1: DIAGNOSIS ====================
with tab1:
    mri_model, inv_class_indices, clinical_bundle = load_models()
    col_left, col_right = st.columns([1, 1.3])

    with col_left:
        st.subheader("Patient Intake & Symptoms")
        p_name = st.text_input("Patient Full Name", value="Muhammad Ahmed")
        c1, c2, c3 = st.columns(3)
        p_age = c1.number_input("Age", 1, 110, 38)
        p_gender = c2.selectbox("Gender", ["Male", "Female", "Other"])
        p_blood = c3.selectbox("Blood Group", ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"])
        p_city = st.selectbox("Select City / Region (For Hospital Referral)", list(PAKISTAN_HOSPITALS.keys()))
        p_history = st.text_area("Past Medical History", value="No diabetes or hypertension. Recurring headaches for 3 weeks.")

        headache_sev = st.slider("Headache Severity (1-10)", 1, 10, 6)
        s1, s2 = st.columns(2)
        vision_loss = s1.selectbox("Blurred / Double Vision?", ["No", "Yes"])
        seizures = s2.selectbox("History of Seizures?", ["No", "Yes"])

        uploaded_file = st.file_uploader("Upload Brain MRI Image", type=["jpg", "png", "jpeg"], key="tab1_uploader")

    with col_right:
        st.subheader("Explainable AI Analysis & Clinical Roadmap")
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            if st.button("Run Complete AI Diagnosis", type="primary"):
                with st.spinner("Running CNN Classification, Grad-CAM Localization & Clinical Staging..."):
                    img_resized = image.resize((224, 224))
                    img_array = np.array(img_resized) / 255.0
                    preds = mri_model.predict(np.expand_dims(img_array, axis=0))[0]
                    pred_idx = int(np.argmax(preds))
                    tumor_type = inv_class_indices[pred_idx]
                    confidence = float(preds[pred_idx] * 100)
                    status = "Tumor Detected" if tumor_type != "notumor" else "No Tumor Detected"

                    # Grad-CAM + Area & Stage
                    gradcam_img, area_mm2, stage = generate_gradcam_and_metrics(image, mri_model, pred_idx, tumor_type)

                    # Clinical Predictions
                    t_encoded = clinical_bundle["le_tumor"].transform([tumor_type])[0]
                    v_num = 1 if vision_loss == "Yes" else 0
                    s_num = 1 if seizures == "Yes" else 0
                    features = np.array([[t_encoded, p_age, headache_sev, v_num, s_num]])

                    risk_idx = clinical_bundle["risk_model"].predict(features)[0]
                    risk_level = clinical_bundle["le_risk"].inverse_transform([risk_idx])[0]
                    duration_months = int(round(clinical_bundle["duration_model"].predict(features)[0]))
                    govt_cost = int(round(clinical_bundle["govt_cost_model"].predict(features)[0], -3))
                    pvt_cost = int(round(clinical_bundle["pvt_cost_model"].predict(features)[0], -3))

                    if "Stage III" in stage:
                        govt_cost = int(govt_cost * 1.25)
                        pvt_cost = int(pvt_cost * 1.25)

                    advice = MEDICAL_ADVICE[tumor_type]
                    hospitals_list = PAKISTAN_HOSPITALS[p_city]
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    # Save to DB
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    c.execute('''
                        INSERT INTO patient_records (
                            date, patient_name, age, gender, blood_group, city, medical_history,
                            tumor_status, tumor_type, confidence, tumor_area_mm2, tumor_stage,
                            risk_level, treatability, duration_months, govt_cost, pvt_cost
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        now_str, p_name, p_age, p_gender, p_blood, p_city, p_history,
                        status, tumor_type.upper(), confidence, area_mm2, stage,
                        risk_level, advice["treatability"], duration_months, govt_cost, pvt_cost
                    ))
                    conn.commit()
                    conn.close()

                    # Display Original vs Grad-CAM Heatmap
                    ic1, ic2 = st.columns(2)
                    ic1.image(image, caption="Original MRI Scan", use_container_width=True)
                    ic2.image(gradcam_img, caption="Grad-CAM AI Attention Heatmap", use_container_width=True)

                    if tumor_type == "notumor":
                        st.success(f"**{status}** (Confidence: {confidence:.2f}%)")
                    else:
                        st.error(f"**{status}: {tumor_type.upper()}** (Confidence: {confidence:.2f}%)")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Estimated Stage", stage.split("(")[0].strip())
                    m2.metric("Tumor Area", f"{area_mm2} mm2")
                    m3.metric("Recovery Time", f"{duration_months} Months" if duration_months > 0 else "N/A")
                    m4.metric("Govt / Pvt (PKR)", f"{govt_cost//1000}K / {pvt_cost//1000}K")

                    st.warning(f"**Risk Level:** {risk_level}  |  **Feasibility:** {advice['treatability']}")

                    # Bilingual Urdu Summary Box
                    st.info(f"**اردو خلاصہ (Patient Urdu Guidance):**\n\n{advice['urdu_summary']}")

                    with st.expander("Medications, Precautions, Diet & Recommended Hospitals", expanded=True):
                        st.markdown(f"**Neurological Impact:** {advice['damage']}")
                        st.markdown(f"**Recommended Medicine Categories:**\n{advice['medicines']}")
                        st.markdown(f"**Precautions:** {advice['precautions']}")
                        st.markdown(f"**Beneficial Diet:** {advice['beneficial']}")
                        st.markdown(f"**Recommended Hospitals in {p_city}:**")
                        for h in hospitals_list:
                            st.write(f"- {h}")

                    pdf_path = generate_pdf_report(
                        {"name": p_name, "age": p_age, "gender": p_gender, "blood": p_blood, "city": p_city, "history": p_history},
                        {"date": now_str, "status": status, "tumor_type": tumor_type, "confidence": confidence,
                         "area": area_mm2, "stage": stage, "risk": risk_level, "duration": duration_months,
                         "govt_cost": govt_cost, "pvt_cost": pvt_cost},
                        advice,
                        hospitals_list
                    )
                    with open(pdf_path, "rb") as f:
                        st.download_button("Download Complete Medical Report (PDF)", data=f, file_name=os.path.basename(pdf_path), mime="application/pdf")
        else:
            st.info("Upload an MRI image on the left and click 'Run Complete AI Diagnosis'.")

# ==================== TAB 2: BEFORE VS AFTER COMPARISON ====================
with tab2:
    st.subheader("Follow-Up MRI Scan Comparison (Treatment Response Tracker)")
    st.write("Upload a patient's **Initial MRI (Before Treatment)** and **Follow-Up MRI (After Treatment)** to measure tumor shrinkage.")
    fc1, fc2 = st.columns(2)
    before_file = fc1.file_uploader("Upload Before-Treatment MRI", type=["jpg", "png", "jpeg"], key="before_scan")
    after_file = fc2.file_uploader("Upload After-Treatment MRI", type=["jpg", "png", "jpeg"], key="after_scan")

    if before_file and after_file:
        img_b = Image.open(before_file).convert("RGB")
        img_a = Image.open(after_file).convert("RGB")
        fc1.image(img_b, caption="Before Treatment", width=260)
        fc2.image(img_a, caption="After Treatment", width=260)

        if st.button("Compare Tumor Reduction", type="primary"):
            mri_model, inv_class_indices, _ = load_models()

            def analyze_single(img):
                arr = np.array(img.resize((224, 224))) / 255.0
                preds = mri_model.predict(np.expand_dims(arr, axis=0))[0]
                idx = int(np.argmax(preds))
                t_type = inv_class_indices[idx]
                _, area, _ = generate_gradcam_and_metrics(img, mri_model, idx, t_type)
                return t_type, float(preds[idx] * 100), area

            type_b, conf_b, area_b = analyze_single(img_b)
            type_a, conf_a, area_a = analyze_single(img_a)

            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Before Scan Area", f"{area_b} mm2", f"Type: {type_b.upper()}")
            r2.metric("After Scan Area", f"{area_a} mm2", f"Type: {type_a.upper()}")

            if area_b > 0:
                change_pct = round(((area_b - area_a) / area_b) * 100, 1)
                if change_pct > 0:
                    r3.metric("Treatment Response", f"{change_pct}% Reduction", "Positive Recovery")
                    st.success(f"Tumor size decreased by **{change_pct}%**. Current treatment protocol is effective.")
                elif change_pct == 0:
                    r3.metric("Treatment Response", "0% Change", "Stable")
                    st.info("Tumor size remains stable. Continue regular monitoring.")
                else:
                    r3.metric("Treatment Response", f"{abs(change_pct)}% Increase", "Needs Review", delta_color="inverse")
                    st.error("Tumor mass appears larger. Immediate oncologist review recommended.")
            else:
                st.info("Initial scan showed no measurable tumor mass.")

# ==================== TAB 3: DATABASE & ANALYTICS ====================
with tab3:
    st.subheader("Hospital Patient Records & Epidemiological Analytics")
    conn = sqlite3.connect(DB_PATH)
    df_records = pd.read_sql_query("SELECT * FROM patient_records ORDER BY id DESC", conn)
    conn.close()

    if df_records.empty:
        st.info("No records available yet. Diagnose a patient in Tab 1 first.")
    else:
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**Tumor Type Distribution**")
            fig1, ax1 = plt.subplots(figsize=(5, 3))
            df_records["tumor_type"].value_counts().plot(kind="bar", color=["#2b5c8f", "#d9534f", "#f0ad4e", "#5cb85c"], ax=ax1)
            ax1.set_ylabel("Patients")
            plt.xticks(rotation=0)
            st.pyplot(fig1)

        with ch2:
            st.markdown("**Risk Level Breakdown**")
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            df_records["risk_level"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax2)
            ax2.set_ylabel("")
            st.pyplot(fig2)

        st.divider()
        st.dataframe(df_records, use_container_width=True)
        csv_data = df_records.to_csv(index=False).encode("utf-8")
        st.download_button("Export Full Database (CSV)", data=csv_data, file_name="clinical_tumor_records.csv", mime="text/csv")