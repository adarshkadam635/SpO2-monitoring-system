"""NumPy inference for the fixed CNN/LSTM architecture in train.py."""
import numpy as np


def export_model(model, path):
    """Export trained weights; TensorFlow is required only by the caller."""
    np.savez_compressed(path, **{f'w{i}': value for i, value in enumerate(model.get_weights())})


class ECGModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.weights = [archive[f'w{i}'].copy() for i in range(11)]

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -80, 80)))

    @staticmethod
    def conv(x, kernel, bias):
        width = kernel.shape[0]
        windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=0)
        return np.maximum(np.einsum('tck,kco->to', windows, kernel) + bias, 0)

    @staticmethod
    def pool(x):
        return x[:len(x) // 2 * 2].reshape(-1, 2, x.shape[1]).max(axis=1)

    def predict(self, samples):
        w = self.weights
        x = self.pool(self.conv(np.asarray(samples, dtype=np.float32)[:, None], w[0], w[1]))
        x = self.pool(self.conv(x, w[2], w[3]))
        hidden = np.zeros(w[5].shape[0], dtype=np.float32)
        state = np.zeros_like(hidden)
        for step in x:
            gates = step @ w[4] + hidden @ w[5] + w[6]
            i, f, candidate, o = np.split(gates, 4)
            state = self.sigmoid(f) * state + self.sigmoid(i) * np.tanh(candidate)
            hidden = self.sigmoid(o) * np.tanh(state)
        dense = np.maximum(hidden @ w[7] + w[8], 0)
        return float(self.sigmoid(dense @ w[9] + w[10]).item())
