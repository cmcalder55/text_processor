import torch
from scipy import sparse
from torch.utils.data import Dataset
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# Custom PyTorch Dataset
class TorchData(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def onehot_encoder_pipeline(categorical_cols, numeric_cols):
    """Applies a column transformer to categorical and numeric features.
    Categorical features are one-hot encoded, while numeric features are standardized.

    The `remainder` parameter is set to 'passthrough' to keep any other columns
    that are not explicitly listed in `categorical_cols` or `numeric_cols`.

    Args:
        categorical_cols (list): List of categorical column names.
        numeric_cols (list): List of numeric column names.

    Returns:
        ColumnTransformer: A ColumnTransformer that applies OneHotEncoder to categorical columns
        and StandardScaler to numeric columns.
    """
    return ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
            ('num', StandardScaler(), numeric_cols)
        ],
        remainder='passthrough'
    )

def preprocess_data(X, y, categorical_cols, numeric_cols):
    # apply preprocessor pipeline
    X_processed = onehot_encoder_pipeline(categorical_cols, numeric_cols
                                          ).fit_transform(X)
    if sparse.issparse(X_processed):
        X_processed = X_processed.toarray()  # Convert sparse matrix to dense if needed

    # Convert to tensors
    X_tensor = torch.tensor(X_processed, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=42
    )
    model_dim = X_tensor.shape[1]
    return X_train, y_train, X_val, y_val, model_dim
