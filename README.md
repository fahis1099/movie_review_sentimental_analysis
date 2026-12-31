# 🎬 Movie Review Sentiment Analysis

<p align="center">
  <strong>Understand the sentiment behind a movie review with machine learning.</strong>
  <br />
  A web application that classifies IMDb movie reviews as <strong>Positive</strong> or <strong>Negative</strong>.
</p>

<p align="center">
  <a href="https://movie-review-sentimental-analysis.vercel.app/"><strong>🚀 Try the Live Demo</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-Machine%20Learning-blue?logo=python" alt="Python" />
  <img src="https://img.shields.io/badge/NLP-TF--IDF-orange" alt="NLP TF-IDF" />
  <img src="https://img.shields.io/badge/Models-Logistic%20Regression%20%7C%20SVM-green" alt="Models" />
  <img src="https://img.shields.io/badge/Deployment-Vercel-black?logo=vercel" alt="Vercel" />
</p>

---

## 🌐 Live Application

**[Open Movie Review Sentiment Analysis](https://movie-review-sentimental-analysis.vercel.app/)**

Enter a movie review and use the application to predict whether its overall sentiment is positive or negative.

## ✨ Features

- **Sentiment prediction:** Classifies movie reviews into Positive and Negative categories.
- **Text preprocessing:** Cleans review text, including HTML tags and non-letter characters.
- **TF-IDF vectorization:** Represents text using unigram and bigram features.
- **Model comparison:** Evaluates Logistic Regression and Linear SVM using cross-validation.
- **Model evaluation:** Calculates accuracy, precision, recall, F1-score and ROC AUC.
- **Visual reports:** Saves evaluation metrics and charts for model analysis.
- **Web interface:** Provides a simple interface for submitting reviews and viewing predictions.
- **Live deployment:** Hosted on Vercel.

## 🧠 Machine Learning Workflow

1. Load and prepare the IMDb movie review dataset.
2. Clean the review text by removing HTML tags and non-letter characters.
3. Convert the processed text into numerical features using TF-IDF (unigrams and bigrams).
4. Compare Logistic Regression and Linear SVM through 3-fold cross-validation.
5. Train an RBF-kernel SVM using a 10,000-review sample as part of model evaluation.
6. Evaluate the models using classification metrics and ROC AUC.
7. Save the selected Linear SVM model and TF-IDF vectorizer for application predictions.

## 🛠️ Tech Stack

| Area | Tools / Technologies |
|---|---|
| Programming language | Python |
| Machine learning | scikit-learn |
| Natural language processing | TF-IDF |
| Models | Logistic Regression, Linear SVM, RBF-kernel SVM |
| Web application | Flask |
| Frontend | HTML, CSS |
| Deployment | Vercel |

## 📁 Project Structure

```text
movie_review_sentimental_analysis/
├── app.py
├── train_model.py
├── requirements.txt
├── requirements-training.txt
├── templates/
├── static/
├── models/
│   ├── sentiment_model.joblib
│   └── tfidf_vectorizer.joblib
├── reports/
│   └── metrics.json
└── ...
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/fahis1099/movie_review_sentimental_analysis.git
cd movie_review_sentimental_analysis
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install training dependencies

```bash
python -m pip install -r requirements-training.txt
```

### 4. Train the models

```bash
python train_model.py
```

This generates the model artifacts and evaluation reports required by the application.

### 5. Start the web application

```bash
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## 📊 Model Evaluation

The training pipeline evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC AUC

Evaluation metrics and charts are saved in the `reports/` directory. The selected Linear SVM model and its TF-IDF vectorizer are saved in `models/`.

## ☁️ Deployment

The application is configured for deployment on Vercel. The deployed function uses the model artifacts already present in the repository; model training is performed locally, not during deployment.

To deploy using the Vercel CLI:

```bash
npm install --global vercel
vercel login
vercel
```

For a production deployment:

```bash
vercel --prod
```

After retraining the model locally, redeploy the application to publish the updated model artifacts.

## 👨‍💻 Author

**Mohammed Fahis M**

- GitHub: [@fahis1099](https://github.com/fahis1099)

---

<p align="center">
  Made with Python and machine learning ❤️
</p>
