import json, subprocess, sys
from pathlib import Path
import pandas as pd

def small_csv(tmpdir):
    df = pd.DataFrame({
        'label': ['ham','spam','ham','spam','ham','spam'],
        'text': [
            "Let's meet tomorrow at 10.",
            "WIN a free prize now!!!",
            "Lunch today?",
            "Congratulations! You have been selected for a prize.",
            "Please see the attached invoice.",
            "Claim your free gift by clicking this link"
        ]
    })
    p = Path(tmpdir) / 'spam.csv'
    df.to_csv(p, index=False)
    return str(p)

def run(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout

def test_perceptron(tmp_path):
    csv = small_csv(tmp_path)
    model = str(tmp_path / 'perceptron.joblib'); vec = str(tmp_path / 'perceptron_vectorizer.joblib')
    out = run([sys.executable, 'perceptron_classifier.py', '--train', csv, '--model', model, '--vectorizer', vec])
    # Perceptron prints metrics JSON from training; in our app it prints JSON too
    metrics = json.loads(out); assert 0.0 <= metrics['accuracy'] <= 1.0
