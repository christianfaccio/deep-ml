# --- cell 1 ---
import numpy as np


def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    """Split rows into train/val/test folds, fit something on the training fold, predict the test fold.

    Returns
    -------
    test_predictions : np.ndarray, shape (len(test_idx),)
    train_idx, val_idx, test_idx : 1-D integer arrays forming a partition of range(len(y))
    """
    idx = np.random.default_rng(seed).permutation(len(y))
    train_idx = idx[:int(train_frac*idx.size)]
    val_idx = idx[int(train_frac*idx.size):int((train_frac+val_frac)*idx.size)]
    test_idx = idx[int((train_frac+val_frac)*idx.size):]
    
    x_train, y_train = X[train_idx], y[train_idx]
    x_val, y_val = X[val_idx], y[val_idx]
    x_test, y_test = X[test_idx], y[test_idx]
    
    x_means, y_means = np.mean(x_train, axis=0), np.mean(y_train)
    params = np.linalg.inv((x_train-x_means).T@(x_train-x_means))@(x_train-x_means).T@(y_train-y_means)    # size (B,1) with B predictors
    
    test_predictions = y_means + (x_test-x_means) @ params
    
    return test_predictions, train_idx, val_idx, test_idx