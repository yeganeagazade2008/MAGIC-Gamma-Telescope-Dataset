import numpy as np

from src.dataset import load_clean, split_xy
from src.preprocessing import add_features, build_preprocessor


def test_feature_engineering():
    X_train, _, _, _ = split_xy(load_clean())

    X_new = add_features(X_train)

    assert X_new.shape[1] == 13
    assert len(X_new) == len(X_train)
    assert X_train.shape[1] == 10

    assert "elongation" in X_new.columns
    assert "ellipse_area" in X_new.columns
    assert "concentration_diff" in X_new.columns

    assert np.isfinite(X_new.to_numpy()).all()


def test_standard_scaler():
    X_train, _, _, _ = split_xy(load_clean())

    preprocessor = build_preprocessor()
    X_scaled = preprocessor.fit_transform(X_train)

    assert X_scaled.shape == X_train.shape
    assert np.allclose(X_scaled.mean(axis=0), 0)
    assert np.allclose(X_scaled.std(axis=0), 1)


def test_transformations():
    X_train, X_test, _, _ = split_xy(load_clean())

    preprocessor = build_preprocessor(
        use_transformations=True
    )

    X_train_new = preprocessor.fit_transform(X_train)
    X_test_new = preprocessor.transform(X_test)

    assert X_train_new.shape == X_train.shape
    assert X_test_new.shape == X_test.shape

    assert np.isfinite(X_train_new).all()
    assert np.isfinite(X_test_new).all()


def test_combined_preprocessing():
    X_train, X_test, _, _ = split_xy(load_clean())

    preprocessor = build_preprocessor(
        use_transformations=True,
        use_feature_engineering=True
    )

    X_train_new = preprocessor.fit_transform(X_train)
    X_test_new = preprocessor.transform(X_test)

    assert X_train_new.shape == (len(X_train), 13)
    assert X_test_new.shape == (len(X_test), 13)

    assert np.isfinite(X_train_new).all()
    assert np.isfinite(X_test_new).all()