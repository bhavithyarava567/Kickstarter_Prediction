# 🎯 Kickstarter Success Prediction – Machine Learning Mini Project (UE23CS352A)

**Course:** UE23CS352A – Machine Learning  
**Section:** C  
**Team Members:**  
- Bhavith Kumar Yarava – PES1UG23CS146  
- Ayush Mittal – PES1UG23CS126  

---

## 🧠 Project Overview
This project predicts whether a Kickstarter campaign will be **successful** or **unsuccessful** using only **pre-launch data** 
such as funding goal, category, currency, and short text blurbs.

The main goal is to empower creators and the platform to identify potentially successful campaigns *before* launch. 
The project replicates and extends the approach from a research paper analyzing Kickstarter project success using machine learning.

---

## 📦 Dataset
- **Source:** Kaggle Kickstarter dataset (~220,000 campaigns) (ks-projects-201801.csv)
- **Features Used:**  
  - Project goal (USD converted)  
  - Category, Main Category, Country, Currency  
  - Project name / short blurb (text)  
- **Target Variable:** `target` → 1 (Successful), 0 (Failed)

Only **static pre-launch features** were used — no post-launch data (e.g., backers, funding progress, social media).

---

## ⚙️ Methodology

### **1️⃣ Preprocessing**
- Removed irrelevant columns (`Unnamed: 0`, `ID`)  
- Encoded categorical features using **LabelEncoder**  
- Generated text embeddings using **SentenceTransformer (MiniLM-L6-v2)**  
- Scaled features with **StandardScaler**

### **2️⃣ Data Balancing**
- Addressed class imbalance using **SMOTE (Synthetic Minority Oversampling Technique)**

### **3️⃣ Models Implemented**
- Logistic Regression  
- Random Forest  
- LightGBM (Gradient Boosting)  
- Soft-Voting Ensemble (combining all three models)

### **4️⃣ Hyperparameter Optimization**
- Tuned LightGBM with **Optuna** (10 trials)  
- Cross-validation strategy: Stratified 2-fold for efficiency

---

## 📊 Results Summary

| Model | Accuracy | F1 Score | ROC-AUC |
|--------|-----------|----------|----------|
| LightGBM | 0.708 | 0.618 | 0.774 |
| Random Forest | 0.646 | 0.607 | 0.709 |
| Logistic Regression | 0.650 | 0.607 | 0.711 |
| **Ensemble (Voting)** | **0.694** | **0.631** | **0.757** |

✅ **Observation:**  
LightGBM achieved the best individual performance, while the ensemble improved stability and recall balance across classes.

---

## 🚀 How to Run

### **1️⃣ Clone the Repository**
```
bash
git clone https://github.com/bhavithyarava567/Kickstarter_Prediction.git
cd Kickstarter_Prediction
```
### **2️⃣Run the Script**
```
python main_kickstarter.py

```

### **3️⃣ Train on Modal GPUs**
```
uv run modal setup                  # one-time login
uv run modal run modal_app.py       # add --optuna-trials 3 for a quicker run
uv run modal volume get kickstarter-outputs models .
```
`modal_app.py` computes the MiniLM name embeddings on a T4 GPU, then trains every model on an L4 GPU:
LightGBM uses a CUDA build, while Logistic Regression, Random Forest and SMOTE run on the GPU through
RAPIDS `cuml.accel`. The saved models are ordinary scikit-learn/LightGBM objects, so they load without a GPU.
Models, the scaler, encoders and metrics are saved to the `kickstarter-outputs` Modal Volume.

### **4️⃣ Run the Flask Demo**
```
uv run python flask_app.py          # http://127.0.0.1:6060
```
Enter a campaign (or pick an example) to see the success probability from each model.
A JSON API is also available at `POST /api/predict` with the fields
`name, category, currency, country, goal, duration_days, launch`.
