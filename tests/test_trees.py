from src.dataset import load_clean, split_xy, FEATURES, TARGET
from src.trees import evaluate_model, train_decision_tree


def test_load_data():
    df = load_clean()

    x = df[FEATURES]
    y = df[TARGET]

    assert x.shape[1] == 10
    assert len(x) == len(y)


def test_split_data():
    df = load_clean()

    x_train, x_test, y_train, y_test = split_xy(df)

    assert len(x_train) == 15124
    assert len(x_test) == 3781
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)


def test_evaluate_model():
    df = load_clean()

    x_train, x_test, y_train, y_test = split_xy(df)

    model = train_decision_tree(x_train, y_train, max_depth=3)

    result = evaluate_model(model, x_test, y_test)

    assert set(result.keys()) == {
        "accuracy", "precision", "recall", "f1", "roc_auc"
    }

    for v in result.values():
        assert 0 <= v <= 1