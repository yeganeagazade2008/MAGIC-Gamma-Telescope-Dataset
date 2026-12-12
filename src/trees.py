# Tree-based models: Decision Tree, Random Forest, XGBoost
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

def load_data(path):
    df = pd.read_csv(path)
    df["class"] = df["class"].map({"g": 1, "h": 0})
    y = df["class"]
    x = df.drop(columns=["class"])
    return x, y

def split_data(x,y):
    x_train, x_test, y_train, y_test =train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
    return x_train, x_test, y_train, y_test

def train_decision_tree(x_train, y_train,max_depth=None):
    model=DecisionTreeClassifier(random_state=42,max_depth=max_depth)
    model.fit(x_train, y_train)
    return model

def train_random_forest(x_train, y_train):
    model=RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model

def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

def train_xgboost(x_train,y_train):
    model=XGBClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model

def save_results(model, name, x_test, y_test):
    metrics=evaluate_model(model, x_test, y_test)
    pd.DataFrame([metrics]).to_csv(f"results/{name}.csv", index=False)
    y_proba = model.predict_proba(x_test)[:, 1]
    np.save(f"results/{name}_proba.npy", y_proba)

def save_search(search, name):
    pd.DataFrame(search.cv_results_).to_csv(f"results/{name}_cv.csv", index=False)
    pd.DataFrame([ {**search.best_params_, "best_cv_roc_auc": search.best_score_} ]).to_csv(f"results/{name}_best.csv", index=False)



def get_feature_importance(model, x_train):
    importance=pd.Series(model.feature_importances_, index=x_train.columns)
    importance = importance.sort_values(ascending=False)
    return importance

def get_permutation_importance(model, x_test, y_test):
    result = permutation_importance(model, x_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc")
    importance=pd.Series(result.importances_mean, index=x_test.columns)
    importance = importance.sort_values(ascending=False)
    return importance

def plot_importance(importance, title, path):
    importance.sort_values().plot(kind="barh")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

def tune_random_forest(x_train, y_train):
    param_dist = {"n_estimators": [100, 200, 300], "max_depth": [8, 12, 16, None], "min_samples_leaf": [1, 2, 5]}
    search = RandomizedSearchCV(RandomForestClassifier(random_state=42),param_distributions=param_dist,n_iter=8,cv=5,scoring="roc_auc",random_state=42, n_jobs=-1)
    search.fit(x_train, y_train)       
    return search.best_estimator_, search

def tune_xgboost(x_train, y_train):
    param_dist = {"n_estimators": [100, 200, 300], "max_depth": [3, 5, 7], "learning_rate": [0.05, 0.1, 0.2], "subsample": [0.8, 1.0]}
    search = RandomizedSearchCV(XGBClassifier(random_state=42),param_distributions=param_dist,n_iter=8,cv=5,scoring="roc_auc",random_state=42, n_jobs=-1)
    search.fit(x_train, y_train)
    return search.best_estimator_, search

def main():
    os.makedirs("results", exist_ok=True)
    x, y = load_data("data/telescope_clean.csv")
    x_train, x_test, y_train, y_test = split_data(x, y)
    model=train_decision_tree(x_train, y_train, max_depth=8)
    save_results(model, "decision_tree", x_test, y_test)
    model=train_random_forest(x_train, y_train)
    save_results(model, "random_forest", x_test, y_test)
    plot_importance(get_feature_importance(model, x_train), "Random Forest: impurity importance", "results/rf_importance.png")
    plot_importance(get_permutation_importance(model, x_test, y_test), "Random Forest: permutation importance", "results/rf_permutation.png")
    model=train_xgboost(x_train, y_train)
    save_results(model, "xgboost", x_test, y_test)
    model,search=tune_random_forest(x_train, y_train)
    save_results(model, "random_forest_tuned", x_test, y_test)
    save_search(search, "random_forest_tuned")
    model,search=tune_xgboost(x_train, y_train)
    save_results(model, "xgboost_tuned", x_test, y_test)
    save_search(search, "xgboost_tuned")

if __name__ == "__main__":
    main()




