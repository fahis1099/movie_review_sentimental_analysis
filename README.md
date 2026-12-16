# Sentiment Analysis Using Classification and SVM

This project trains machine-learning models to classify IMDB movie reviews as positive or negative.

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements-training.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000`.

## Training

`train_model.py`:

- cleans HTML tags and non-letter characters
- creates unigram/bigram TF-IDF features
- performs 3-fold cross-validation for Logistic Regression and Linear SVM
- trains an RBF-kernel SVM on a 10,000-review sample
- evaluates models with accuracy, precision, recall, F1 and ROC AUC
- saves metrics and charts in `reports/`
- saves the selected Linear SVM and TF-IDF vectorizer in `models/`

## Deploy to Vercel

The project is configured for Vercel's Python runtime. The dataset, training script, training-only dependencies, and generated PNG reports are excluded from the deployed function. Keep these runtime files in the deployment:

- `app.py`
- `requirements.txt`
- `templates/`
- `static/`
- `models/sentiment_model.joblib`
- `models/tfidf_vectorizer.joblib`
- `reports/metrics.json`

Train the model before deploying so the model files and metrics report exist. To deploy from this folder using the Vercel CLI:

```powershell
npm install --global vercel
vercel login
vercel
```

Follow the prompts to link or create a Vercel project. The first deployment may be production; check the prompts before confirming. For subsequent production deployments, run `vercel --prod`. You can also import the project from a Git repository in the Vercel dashboard.

The Vercel function uses the checked-in model artifacts; it does not train the model during deployment. Retrain locally and redeploy to publish an updated model.
