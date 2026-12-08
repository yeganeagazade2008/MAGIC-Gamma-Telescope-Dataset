from src.classical_models import (
    evaluate_model,
    load_data,
    split_data,
    train_knn,
    train_logistic_regression,
    train_naive_bayes,
)


def test_load_data():
    x, y = load_data("data/telescope_clean.csv")
    assert x.shape[1] == 10
    assert len(x) == len(y)
    assert set(y.unique()).issubset({0, 1})


def test_split_data():
    x, y = load_data("data/telescope_clean.csv")
    x_train, x_test, y_train, y_test = split_data(x, y)
    assert len(x_test) == 3781
    assert len(x_train) + len(x_test) == len(x)


def test_classical_models_evaluation():
    x, y = load_data("data/telescope_clean.csv")
    x_train, x_test, y_train, y_test = split_data(x, y)

    trained_models = [
        train_logistic_regression(x_train, y_train, max_iter=500),
        train_knn(x_train, y_train, n_neighbors=5),
        train_naive_bayes(x_train, y_train),
    ]

    expected_keys = {"accuracy", "precision", "recall", "f1", "roc_auc"}
    for model in trained_models:
        result = evaluate_model(model, x_test, y_test)
        assert set(result.keys()) == expected_keys
        for value in result.values():
            assert 0.0 <= value <= 1.0