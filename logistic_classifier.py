import argparse, json, sys
from pathlib import Path
import joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def load_data(csv_path):
    df = pd.read_csv(csv_path).dropna(subset=['label','text'])
    y = (df['label'].str.lower().str.strip()=='spam').astype(int).values
    X = df['text'].astype(str).values
    return X, y

def train(csv_path, model_out, vect_out, metrics_out):
    import numpy as np
    X, y = load_data(csv_path)
    strat = y if len(set(y))>1 and min((y==0).sum(), (y==1).sum())>=2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.33, random_state=42, stratify=strat)
    vect = TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1,2), min_df=1)
    Xtr_v = vect.fit_transform(Xtr); Xte_v = vect.transform(Xte)
    model = LogisticRegression(max_iter=200).fit(Xtr_v, ytr)
    yhat, auc = ((model.predict_proba(Xte_v)[:,1]>=0.5).astype(int), (roc_auc_score(yte, model.predict_proba(Xte_v)[:,1]) if len(set(yte))>1 else float('nan')))
    acc = accuracy_score(yte, yhat)
    prec, rec, f1, _ = precision_recall_fscore_support(yte, yhat, average='binary', zero_division=0)
    metrics = dict(accuracy=acc, precision=prec, recall=rec, f1=f1, roc_auc=auc)
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out); joblib.dump(vect, vect_out)
    with open(metrics_out,'w') as f: json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

def predict_text(model_path, vect_path, text):
    model = joblib.load(model_path); vect = joblib.load(vect_path)
    X = vect.transform([text])
    pred = (model.predict_proba(X)[:,1]>=0.5).astype(int)[0]
    print('spam' if int(pred)==1 else 'ham')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', help='Path to CSV with columns label,text')
    ap.add_argument('--model', required=True, help='Path to save/load model')
    ap.add_argument('--vectorizer', default=None, help='Path to save/load vectorizer')
    ap.add_argument('--predict', help='Predict a single text: string or - for stdin')
    args = ap.parse_args()
    vect_path = args.vectorizer or (str(Path(args.model).with_suffix('')) + '_vectorizer.joblib')
    metrics_path = str(Path(args.model).with_suffix('')) + '_metrics.json'
    if args.train:
        train(args.train, args.model, vect_path, metrics_path)
    if args.predict is not None:
        text = sys.stdin.read().strip() if args.predict=='-' else args.predict
        predict_text(args.model, vect_path, text)

if __name__ == '__main__':
    main()
