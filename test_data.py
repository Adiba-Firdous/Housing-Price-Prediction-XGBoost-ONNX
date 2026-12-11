from src.data_utils import load_dataset, split_features_target
from src.config import FEATURES, TARGET

def test_dataset_schema_and_shapes():
    df = load_dataset()
    X, y = split_features_target(df)
    assert len(df) >= 50
    assert list(X.columns) == FEATURES
    assert y.name == TARGET
    assert X.shape[0] == y.shape[0]
    assert not X.isnull().any().any()
