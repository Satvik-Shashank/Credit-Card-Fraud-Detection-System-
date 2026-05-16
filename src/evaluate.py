import matplotlib
matplotlib.use('Agg')  # needed so matplotlib doesnt try to open a window
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

os.makedirs('outputs/plots', exist_ok=True)


def evaluate_model(model, X_test, y_test, model_name):
    print(f"\n--- {model_name} ---")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))
    print("Avg Precision:", round(average_precision_score(y_test, y_prob), 4))

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'outputs/plots/{model_name}_confusion_matrix.png')
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'outputs/plots/{model_name}_roc_curve.png')
    plt.close()

    # precision-recall curve (better than ROC for imbalanced data)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    plt.figure()
    plt.plot(recall, precision, label=f'AP = {ap:.3f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'outputs/plots/{model_name}_pr_curve.png')
    plt.close()

    print(f"plots saved for {model_name}")

    return {
        'model': model_name,
        'roc_auc': round(roc_auc_score(y_test, y_prob), 4),
        'avg_precision': round(average_precision_score(y_test, y_prob), 4)
    }
