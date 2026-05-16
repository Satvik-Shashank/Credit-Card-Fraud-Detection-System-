import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_all_models(X_train, y_train):
    os.makedirs('outputs/models', exist_ok=True)

    # --- Logistic Regression ---
    # good baseline model, simple and fast
    # class_weight='balanced' tells it to pay more attention to fraud cases
    print("training logistic regression...")
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_train, y_train)
    joblib.dump(lr, 'outputs/models/logistic_regression.pkl')
    print("saved logistic_regression.pkl")

    # --- Random Forest ---
    # better than LR because it learns non-linear patterns
    print("training random forest...")
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    joblib.dump(rf, 'outputs/models/random_forest.pkl')
    print("saved random_forest.pkl")

    # --- XGBoost ---
    # usually the best performer on tabular data
    print("training xgboost...")
    xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', n_jobs=-1)
    xgb.fit(X_train, y_train)
    joblib.dump(xgb, 'outputs/models/xgboost.pkl')
    print("saved xgboost.pkl")

    print("\nall models trained and saved!")

    # return all 3 so we can evaluate them in main
    return {
        'logistic_regression': lr,
        'random_forest': rf,
        'xgboost': xgb
    }
