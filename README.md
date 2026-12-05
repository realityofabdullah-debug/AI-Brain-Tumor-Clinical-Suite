# 🧠 AI-Based Brain Tumor Clinical Decision Support Suite

An end-to-end **Multi-Modal Clinical AI System** designed to assist neurologists, oncologists, and healthcare professionals in brain MRI tumor classification, explainable localization, clinical staging, patient counseling, and treatment progress tracking.



## 🚀 Key Clinical & Technical Features

* **🔐 Doctor Authentication Portal:** Role-based clinical login dashboard (`admin` / `1234`) ensuring secure patient data access.
* **🔬 Multi-Class MRI Classification (Deep Learning):** Convolutional Neural Network (CNN) trained to classify MRI scans into four categories: **Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**.
* **🔥 Explainable AI (Grad-CAM Heatmaps):** Generates visual attention heatmaps overlaid on original brain MRIs to highlight the exact tumor region influencing the AI's decision.
* **📏 Tumor Area ($mm^2$) & Stage Estimation:** Uses OpenCV image processing on activation maps to estimate tumor area and classify severity (**Stage I, Stage II, or Stage III/IV**).
* **🩺 Multi-Modal Clinical Risk & Cost Predictor:** Integrates patient symptoms (headache severity, vision impairment, seizures) and age with MRI results using Scikit-Learn models to estimate risk level, recovery timeline, and Government vs. Private treatment expenses in PKR.
* **🌐 Bilingual Medical Guidance (English & Urdu):** Provides structured clinical recommendations alongside easy-to-understand **Urdu summaries** for patients and families.
* **🏥 Pakistan Hospital & Specialist Locator:** Recommends specialized neurosurgery and oncology centers across major cities (**Lahore, Islamabad/Rawalpindi, Sargodha/Faisalabad, Karachi, Multan/Bahawalpur**).
* **📉 Before vs. After Treatment Progress Tracker:** Compares initial and follow-up MRI scans to calculate percentage tumor shrinkage or growth over time.
* **📄 Automated PDF Clinical Reports & Analytics:** Generates downloadable patient medical reports (FPDF) and stores patient history in an **SQLite** database with interactive epidemiological charts and CSV export.

---

## 🛠️ Technology Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Frontend & Dashboard** | Streamlit |
| **Deep Learning & Explainability** | TensorFlow / Keras (CNN), Grad-CAM |
| **Computer Vision** | OpenCV (`cv2`), Pillow (PIL), NumPy |
| **Clinical ML & Analytics** | Scikit-Learn, Pandas, Matplotlib |
| **Database & Reporting** | SQLite3, FPDF |

---

## 📂 Project Structure

```text
AI-Brain-Tumor-Clinical-Suite/
├── app.py                # Main Streamlit Multi-Tab Clinical Application
├── train-model.py        # CNN & Clinical Machine Learning Training Pipeline
├── models/               # Saved Keras CNN Model & Clinical Encoders/Models
├── database/             # SQLite Patient Records Database (patients_history.db)
├── reports/              # Auto-Generated Clinical PDF Reports
└── README.md             # Project Documentation
