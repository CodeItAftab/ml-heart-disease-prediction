

Readme · MD
# ❤️ Heart Disease Prediction using Machine Learning
 
An end-to-end machine learning project that predicts whether a patient is likely to have heart disease based on clinical parameters. The project covers the full pipeline — data exploration, model training and comparison, hyperparameter tuning, and deployment as a live, interactive web app.
 
🔗 **Live App:** [ml-heart-disease-classification-app.streamlit.app](https://codeitaftab-ml-heart-disease-classification-app.streamlit.app)
 
---
 
## 📌 Problem Definition
 
> Given clinical parameters about a patient, can we predict whether or not they have heart disease?
 
## 📊 Data
 
The dataset used is the **Cleveland Heart Disease dataset** from the UCI Machine Learning Repository, containing 303 patient records with 13 clinical features and 1 target variable (presence/absence of heart disease).
 
- [UCI Repository](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [Kaggle Version](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data/data)
 
### Features
 
| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true, 0 = false) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise induced angina (1 = yes, 0 = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (0–2) |
| `ca` | Number of major vessels colored by fluoroscopy (0–4) |
| `thal` | Thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect) |
| `target` | 1 = heart disease present, 0 = absent |
 
## 🧠 Modelling Approach
 
Three classification models were trained and compared:
 
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest Classifier
 
**Evaluation included:**
- Train/test split and baseline scoring
- Hyperparameter tuning with `RandomizedSearchCV` and `GridSearchCV`
- Cross-validated accuracy, precision, recall, and F1-score
- ROC curve and AUC score
- Confusion matrix and classification report
 
**Best model:** Logistic Regression (tuned) — achieved **88% accuracy** and **92% recall** on the test set. This model was exported and used for deployment.
 
## 🚀 Deployment
 
The final model is deployed as an interactive **Streamlit** web app, allowing users to input clinical parameters and get a real-time prediction with the associated probability.
 
### Run it locally
 
```bash
git clone https://github.com/CodeItAftab/ml-heart-disease-prediction.git
cd ml-heart-disease-prediction/heart-disease-app
pip install -r requirements.txt
streamlit run app.py
```
 
## 🗂️ Project Structure
 
```
ml-heart-disease-prediction/
├── data/
│   └── heart-disease.csv
├── models
│   └── heart-disease-logreg-model.pkl # Exported trained model
├── heart-disease-app/
│   ├── app.py                          # Streamlit app
│   ├── heart-disease-logreg-model.pkl  # Exported trained model
│   └── requirements.txt                # App dependencies
├── end-to-end-heart-disease-classification.ipynb   # Full analysis & modelling notebook
└── README.md
```
 
## 🛠️ Tech Stack
 
- **Language:** Python
- **Data Analysis:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** scikit-learn
- **Deployment:** Streamlit, Streamlit Community Cloud
- **Model Persistence:** joblib
 
## ⚠️ Disclaimer
 
This project is for educational purposes only and is **not a medical diagnostic tool**. Predictions are based on a small, historical dataset and should not be used for real clinical decision-making. Always consult a qualified healthcare professional.
 
## 👤 Author
 
**Aftab Alam**
- GitHub: [@CodeItAftab](https://github.com/CodeItAftab)
 
