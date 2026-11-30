from src.trees import load_data, split_data, evaluate_model, train_decision_tree
def test_load_data():
    x, y = load_data("data/telescope_clean.csv")
    assert x.shape[1] == 10
    assert len(x) == len(y)

def test_split_data():
    x, y = load_data("data/telescope_clean.csv")
    x_train, x_test, y_train, y_test = split_data(x, y)
    assert len(x_test) == 3781

def test_evaluate_model():
    x, y = load_data("data/telescope_clean.csv")
    x_train, x_test, y_train, y_test = split_data(x, y)
    model=train_decision_tree(x_train, y_train, max_depth=3)
    result = evaluate_model(model, x_test, y_test)
    assert set(result.keys()) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    for v in result.values():
        assert 0 <= v <= 1