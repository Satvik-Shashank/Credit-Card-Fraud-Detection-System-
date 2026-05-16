import sys
sys.path.append('.')

from src.preprocess import load_and_clean, scale_features, split_data, apply_smote
from src.train import train_all_models
from src.evaluate import evaluate_model
from src.explain import explain_with_shap

# ---- STEP 1: load and preprocess data ----
df = load_and_clean('data/creditcard.csv')
df = scale_features(df)
X_train, X_test, y_train, y_test = split_data(df)
X_train, y_train = apply_smote(X_train, y_train)

# ---- STEP 2: train models ----
models = train_all_models(X_train, y_train)

# ---- STEP 3: evaluate each model ----
results = []
for name, model in models.items():
    result = evaluate_model(model, X_test, y_test, name)
    results.append(result)

# print a quick summary at the end
print("\n========== RESULTS SUMMARY ==========")
for r in results:
    print(f"{r['model']:25s}  ROC-AUC: {r['roc_auc']}  Avg-Precision: {r['avg_precision']}")

# ---- STEP 4: SHAP on random forest (usually best model) ----
explain_with_shap(models['random_forest'], X_test, 'random_forest')

print("\ndone! check outputs/plots for all charts")
