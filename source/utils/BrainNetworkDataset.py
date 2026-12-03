import numpy as np

from typing import Optional


def is_nan(matrix: np.ndarray) -> bool:
    if np.isnan(matrix).any():
        return True
    else:
        return False


def balance_weights_to_ones(matrix: np.array) -> np.ndarray:
    matrix[matrix != 0] = 1
    return matrix


def sys_normalized_adjacency(adj_batch: np.ndarray, add_self_loop: bool = True) -> np.ndarray:
    """
    对称归一化，D^{-1/2} Adj  D^{-1/2}
    :param adj:
    :return:
    """
    S, N, _ = adj_batch.shape

    if add_self_loop:
        I = np.eye(N)
        adj_batch = adj_batch + I

    degrees = np.sum(adj_batch, axis=2)
    epsilon = 1e-10
    d_inv_sqrt = np.power(degrees + epsilon, -0.5)
    d_inv_sqrt = d_inv_sqrt.reshape(S, N, 1)
    temp = adj_batch * d_inv_sqrt
    d_inv_sqrt_T = d_inv_sqrt.reshape(S, 1, N)
    norm_adj_batch = d_inv_sqrt_T * temp

    return norm_adj_batch


def rw_normalized_adjacency(adj, is_self_edge: bool = True):
    """
    随机游走归一化邻接矩阵
    D^{-1} Adj  D^{-1}
    :param adj: 邻接矩阵
    :return: 归一化后邻接矩阵
    """
    if is_self_edge:
        adj = add_self_loops(adj)
    for idx in range(adj.shape[0]):
        row_sum = adj[idx].sum(axis=1)
        D_inv = np.power(row_sum, -1).flatten()
        D_inv[np.isinf(D_inv)] = 0.
        D_diag = np.diag(D_inv)
        adj[idx] = D_diag @ adj[idx]
    return adj


def add_self_loops(adj: np.ndarray) -> np.ndarray:
    identity_matrix = np.eye(adj.shape[1])
    return adj + identity_matrix

def remove_noise_correlation(corr_arr, de_negative = True, top_ratio = 0.3):
    samples, n_regions, _ = corr_arr.shape

    corr_arr = np.nan_to_num(corr_arr, nan=0.0, posinf=0.0, neginf=0.0)
    corr_arr = np.clip(corr_arr, -1.0, 1.0)

    if de_negative:
        corr_arr[corr_arr < 0] = 0

    corr_list = []
    n_keep = max(1, int(n_regions * top_ratio))
    for i in range(samples):
        corr = corr_arr[i]
        adj = np.zeros_like(corr, dtype=np.float32)
        for node in range(n_regions):
            node_conn = corr[node]
            top_idx = node_conn.argsort()[::-1][:n_keep]
            adj[node, top_idx] = corr[node, top_idx]
        adj = np.maximum(adj, adj.T)
        corr_list.append(adj)
    corr_arr_ = np.stack(corr_list, axis=0)

    return corr_arr_


class FunctionalBrainNetwork():
    def __init__(self, path: str, balance_weights: bool = False, normalized: Optional[str] = 'sys'):
        self.corr, self.label = self.load_data(path)
        self.corr = remove_noise_correlation(self.corr, de_negative=True, top_ratio=0.3)

        self.adjs = self.corr
        self.features = self.corr

        if balance_weights:
            self.adjs  = balance_weights_to_ones(self.adjs)

        if normalized is not None:
            if normalized.lower() == 'sys':
                self.adjs = sys_normalized_adjacency(self.adjs)
            elif normalized.lower() == 'rw':
                self.adjs = rw_normalized_adjacency(self.adjs)

    def load_data(self, path):
        data = np.load(path, allow_pickle=True).item()
        self.label = data['label']
        self.corr = data['corr']
        return self.corr, self.label


    def get_data(self):
        if is_nan(self.label) or is_nan(self.features) or is_nan(self.adjs):
            raise ValueError("Encountered NaN value form labels or features or adj.")

        return self.features.astype(np.float32), self.adjs.astype(np.float32), self.label.astype(np.int32)