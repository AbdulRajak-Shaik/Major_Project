"""
One-time script to regenerate global_model.pkl with a properly fitted scaler.
Run this once from the project root to fix the NotFittedError.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.logistic import LogisticHeartDiseaseModel
import pandas as pd

model = LogisticHeartDiseaseModel()
df = pd.read_csv('dataset/heart.csv')
metrics = model.train(df)
model.save_model('models/global_model.pkl')

print("SUCCESS: global_model.pkl regenerated with fitted scaler!")
print("Accuracy: {:.2f}%".format(metrics['accuracy'] * 100))
print("Scaler mean_ exists:", hasattr(model.scaler, 'mean_'))
