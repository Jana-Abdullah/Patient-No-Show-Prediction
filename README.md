# 🏥 Patient No-Show Prediction

Predicting whether a patient will miss a scheduled medical appointment, so that clinics can act early — through targeted reminders, smarter scheduling, and better resource allocation.

**Type:** Binary Classification · **Tools:** Python (pandas, scikit-learn, seaborn) · **Notebook:** end-to-end (cleaning → EDA → feature engineering → modeling → evaluation)

---

## 📌 Overview

Missed appointments ("no-shows") waste clinical time, leave slots empty, and reduce healthcare efficiency. This project builds and evaluates machine learning models that predict, **before** an appointment, whether a patient is likely to miss it — turning that prediction into actionable scheduling decisions.

## 🎯 Why It Matters

No-shows are a significant operational and financial problem in healthcare worldwide, including in **Saudi Arabia**:

- Studies report no-show rates of roughly **11%–30%** across Saudi healthcare facilities.
- One study estimated losses of about **$7 million** from **67,000** missed appointments.
- National systems such as the **Mawid** appointment platform are actively used to manage and reduce no-shows, aligned with the **Vision 2030** healthcare transformation.

> *The dataset used here is from Brazil (publicly available, real, row-level), since detailed Saudi appointment records are held within institutions and are not publicly downloadable. The modeling approach and insights are directly transferable to the Saudi healthcare context.*
> *(Add source links for the figures above.)*

## 📊 Dataset

- **Source:** [Medical Appointment No Shows — Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments)
- **Size:** 110,527 appointments × 14 columns (real data, Brazil, 2016)
- **Target:** `NoShow` (1 = patient missed the appointment, 0 = attended)
- **Class balance:** imbalanced — roughly **20%** of appointments are no-shows

## 🔧 Workflow

1. **Data Cleaning** — removed invalid negative ages, dropped identifier columns, encoded the target, converted date columns to datetime.
2. **Feature Engineering** — created `WaitingDays` (days between scheduling and appointment), removed invalid negative waiting times, simplified `Handcap` to a binary feature.
3. **Exploratory Data Analysis** — examined no-show behavior across gender, age, waiting time, SMS reminders, scholarship status, and chronic conditions.
4. **Modeling** — trained Logistic Regression, Balanced Logistic Regression, and Random Forest.
5. **Evaluation & Interpretation** — compared models with metrics suited to imbalanced data, and analyzed feature importance.

## 🔍 Key Findings

- **Waiting time is the strongest driver of no-shows.** Same-day appointments had a no-show rate of just **4.6%**, rising steadily to **33%** for waits over 30 days — roughly **7× higher**.
- Patients who **received SMS reminders** had *higher* no-show rates (27.6% vs 16.7%). This likely reflects **selection bias** — reminders were probably targeted at already higher-risk patients — rather than reminders causing no-shows.
- **Gender** had minimal impact on attendance.
- **Scholarship** status showed a modest association with no-shows.
- Patients with **chronic conditions** (hypertension, diabetes) were slightly *more* likely to attend.
- Overall, **waiting time mattered far more than demographic or medical factors.**

## 🤖 Models & Results

Because the data is imbalanced, **accuracy is misleading** — a model predicting "everyone attends" reaches ~80% accuracy while catching no one. **Recall** (catching actual no-shows) and **F1** are the meaningful metrics here.

| Model | Accuracy | Recall (No-Show) | F1 (No-Show) | ROC-AUC |
|-------|----------|------------------|--------------|---------|
| Logistic Regression | 0.80 | 0.02 | 0.03 | 0.665 |
| **Balanced Logistic Regression** | 0.65 | **0.58** | **0.40** | 0.665 |
| Random Forest | 0.77 | 0.24 | 0.30 | 0.710 |

The plain model's 80% accuracy hid near-zero recall. Adding `class_weight='balanced'` raised recall from **2% → 58%**, at the cost of some accuracy — an acceptable trade-off when the goal is detecting no-shows.

## 🏆 Final Model

**Balanced Logistic Regression** was selected. Although Random Forest had a slightly higher ROC-AUC (0.71), the business objective is to **catch patients likely to miss appointments**, and Balanced Logistic Regression delivered the best recall (58%) and F1 for that goal.

**Honest note on performance:** even the best model is modest — the available features carry limited predictive signal. This is a genuine characteristic of the data and is reported transparently rather than masked by an inflated accuracy figure.

## 💡 Business Recommendations

- Reduce appointment waiting times where possible.
- Prioritize patients with long waiting periods for reminder campaigns.
- Use the model to flag high-risk patients before their appointments.
- Allocate resources more efficiently by anticipating likely no-shows.
- Continuously monitor attendance patterns and retrain the model on new data.

## ⚠️ Limitations

- Data is from Brazilian facilities (2016) and may not generalize to all healthcare systems.
- Limited patient information; no historical attendance records.
- Imbalanced classes (far fewer no-shows than attendances).
- External factors (transportation, weather, patient satisfaction) were unavailable.

## 🛠️ Tech Stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib

## ▶️ How to Run

1. Download the dataset from the [Kaggle link](https://www.kaggle.com/datasets/joniarroba/noshowappointments).
2. Install dependencies: `pip install pandas numpy scikit-learn seaborn matplotlib jupyter`
3. Open and run `medical_appointment_no_show_prediction.ipynb` top to bottom.
