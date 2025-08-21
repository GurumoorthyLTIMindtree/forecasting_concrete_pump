"""
Model training and evaluation.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def train_model(data: pd.DataFrame, target_col: str, model_path: str = "models/model.pkl"):

    # Drop datetime and ID columns before training
    X = data.drop(columns=[target_col])
    datetime_cols = X.select_dtypes(include=["datetime", "datetimetz", "datetime64[ns]"]).columns
    id_cols = [col for col in X.columns if col.lower() in ["imei", "assetid", "assetcode"]]
    drop_cols = list(datetime_cols) + id_cols
    if drop_cols:
        X = X.drop(columns=drop_cols)
    y = data[target_col]

    # Check class imbalance
    class_counts = y.value_counts()
    print("Class distribution:\n", class_counts)
    if len(class_counts) == 1 or min(class_counts) < 0.05 * len(y):
        print("WARNING: Severe class imbalance detected. Consider resampling (SMOTE, undersampling) or using balanced class weights.")

    # (Optional) Add resampling here if needed
    # from imblearn.over_sampling import SMOTE
    # sm = SMOTE(random_state=42)
    # X_train, y_train = sm.fit_resample(X_train, y_train)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Model evaluation:\n", classification_report(y_test, preds))
    # Print recall for failure class if present
    if 1 in y_test.values:
        from sklearn.metrics import recall_score
        recall = recall_score(y_test, preds, pos_label=1)
        print(f"Recall for failure class: {recall:.2f}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    return model


def plot_roc_auc(y_true, y_score, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc='lower right')
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.title('Confusion Matrix')
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
