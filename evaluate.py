import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

def evaluate(model, X, y, label_encoder):
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        preds = model(torch.LongTensor(X).to(device))
        preds = preds.argmax(dim=1).cpu().numpy()

    print(classification_report(y, preds, target_names=label_encoder.classes_))
    print("Confusion Matrix:\n", confusion_matrix(y, preds))
