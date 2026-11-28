"""RecBole LightGCN with a SciPy-compatible adjacency constructor only."""

import numpy as np
import scipy.sparse as sp
import torch

from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.model.general_recommender.lightgcn import LightGCN as RecBoleLightGCN


class LightGCN(RecBoleLightGCN):
    def get_norm_adj_mat(self):
        """Replace removed ``dok._update``; retain RecBole's degree epsilon."""
        interactions = self.interaction_matrix
        rows = np.concatenate((interactions.row, interactions.col + self.n_users))
        cols = np.concatenate((interactions.col + self.n_users, interactions.row))
        size = self.n_users + self.n_items
        adjacency = sp.coo_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(size, size)
        ).tocsr()
        adjacency.data[:] = 1
        degrees = np.diff(adjacency.indptr).astype(np.float64) + 1e-7
        diagonal = sp.diags(np.power(degrees, -0.5))
        normalized = (diagonal @ adjacency @ diagonal).tocoo()
        return torch.sparse_coo_tensor(
            torch.from_numpy(np.stack((normalized.row, normalized.col))).long(),
            torch.from_numpy(normalized.data).float(),
            (size, size),
        ).coalesce()
