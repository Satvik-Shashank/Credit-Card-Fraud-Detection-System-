import matplotlib
matplotlib.use('Agg')  # needed so matplotlib doesnt try to open a window
import shap
import matplotlib.pyplot as plt
import os

os.makedirs('outputs/plots', exist_ok=True)


def explain_with_shap(model, X_test, model_name):
    print(f"\nrunning SHAP for {model_name}...")

    # take a small sample so it doesnt take forever
    X_sample = X_test.sample(300, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # for random forest shap_values is a list [class0, class1]
    # we want class 1 which is fraud
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    # summary plot shows which features matter most
    shap.summary_plot(sv, X_sample, show=False)
    plt.title(f'SHAP Summary - {model_name}')
    plt.tight_layout()
    plt.savefig(f'outputs/plots/{model_name}_shap_summary.png', bbox_inches='tight')
    plt.close()

    print(f"shap plot saved for {model_name}")
