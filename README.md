# 📧 Spam Classifier Web App  

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)  
[![Flask](https://img.shields.io/badge/Flask-2.0-black?logo=flask)](https://flask.palletsprojects.com/)  
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikitlearn)](https://scikit-learn.org/stable/)  

A **Flask + scikit-learn web app** that classifies SMS messages as **Spam** or **Ham** using a Naive Bayes model.  
Trained on the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).  

---

## 🚀 Quick Start  

```bash
# Clone repo
git clone https://github.com/<your-username>/spam-classifier-webapp.git
cd spam-classifier-webapp

# Install dependencies
pip install -r requirements.txt

# Train model
python train_model.py

# Run Flask app
python app.py
