import numpy as np
import torch
import torch.nn.functional as F
import torch_sparse
from torch import nn
from torch.nn import Linear, Bilinear
from torch_geometric.utils import add_self_loops
from torch_geometric.utils import to_undirected
from torch_sparse.matmul import spmm_add

from utils import overlap, get_homophily_heterophily_basis

EPS = 1e-5
torch.set_printoptions(profile="full")


class Encoder(nn.Module):
    def __init__(self, in_channels, hid_channels, out_channels, K, tau):
        super().__init__()
        self.lin_s = Linear(in_channels, hid_channels)
        self.lin_t = Linear(in_channels, hid_channels)
        self.lin = Linear(hid_channels, out_channels)
        self.af = nn.Tanh()
        self.K = K + 1
        self.tau = nn.Parameter(torch.tensor(tau))
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / self.K
        TEMP = np.random.uniform(bound, bound, self.K)
        self.comb_weight = nn.Parameter(torch.FloatTensor(TEMP).view(-1, self.K, 1))

    def forward(self, x, edge_index):
        s = self.af(self.lin_s(x))
        t = self.af(self.lin_t(x))
        feat = torch.cat([s, t], dim=0)
        edge_index_bipartite = torch.vstack([edge_index[0], edge_index[1] + x.shape[0]])
        edge_index_bipartite = to_undirected(edge_index_bipartite)
        edge_index_bipartite, _ = add_self_loops(edge_index_bipartite, num_nodes=2 * x.shape[0])
        homophily_x, heterophily_x, dim = get_homophily_heterophily_basis(edge_index_bipartite, feat,
                                                                          self.K - 1)
        homophily_x = homophily_x.view(-1, self.K, dim)
        heterophily_x = heterophily_x.view(-1, self.K, dim)
        tau = torch.sigmoid(self.tau)
        combine_x = homophily_x * tau + heterophily_x * (1.0 - tau)
        combine_x = self.af(self.lin(combine_x))
        combine_x = combine_x * self.comb_weight
        combine_x = torch.sum(combine_x, dim=1)
        return combine_x


class DirectedCommonNeighborDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.lin1 = Linear(8 * channels, 2 * channels)
        self.lin2 = Linear(2 * channels, 1)
        self.af = nn.Tanh()

    def forward(self, x, edge_index, edge_label_index):
        N = x.shape[0] // 2
        adjoverlap_out_out, adjoverlap_out_in, adjoverlap_in_in, adjoverlap_in_out = overlap(edge_index,
                                                                                             edge_label_index,
                                                                                             N)
        row = adjoverlap_out_out.storage._row
        col = adjoverlap_out_out.storage._col
        p, q = adjoverlap_out_out.storage._sparse_sizes
        adjoverlap_out_out_t = torch_sparse.SparseTensor(row=row, col=col + N, sparse_sizes=(p, 2 * q)).fill_value_(1.0)
        source_out_target_out = spmm_add(adjoverlap_out_out_t, x)
        row = adjoverlap_out_in.storage._row
        col = adjoverlap_out_in.storage._col
        p, q = adjoverlap_out_in.storage._sparse_sizes
        adjoverlap_out_in_t = torch_sparse.SparseTensor(row=row, col=col + N, sparse_sizes=(p, 2 * q)).fill_value_(1.0)
        adjoverlap_out_in_s = torch_sparse.SparseTensor(row=row, col=col, sparse_sizes=(p, 2 * q)).fill_value_(1.0)
        source_out_target_in = torch.cat([spmm_add(adjoverlap_out_in_t, x), spmm_add(adjoverlap_out_in_s, x)], dim=1)
        row = adjoverlap_in_in.storage._row
        col = adjoverlap_in_in.storage._col
        p, q = adjoverlap_in_in.storage._sparse_sizes
        adjoverlap_in_in_s = torch_sparse.SparseTensor(row=row, col=col, sparse_sizes=(p, 2 * q)).fill_value_(1.0)
        source_in_target_in = spmm_add(adjoverlap_in_in_s, x)
        row = adjoverlap_in_out.storage._row
        col = adjoverlap_in_out.storage._col
        p, q = adjoverlap_in_out.storage._sparse_sizes
        adjoverlap_in_out_t = torch_sparse.SparseTensor(row=row, col=col + N, sparse_sizes=(p, 2 * q)).fill_value_(1.0)
        adjoverlap_in_out_s = torch_sparse.SparseTensor(row=row, col=col, sparse_sizes=(p, 2 * q)).fill_value_(1.0)
        source_in_target_out = torch.cat([spmm_add(adjoverlap_in_out_s, x), spmm_add(adjoverlap_in_out_t, x)], dim=1)
        s = x[edge_label_index[0]]
        t = x[edge_label_index[1] + N]
        st = torch.cat([s, t], dim=1)
        st_dcn = torch.cat(
            [st, source_out_target_out, source_out_target_in, source_in_target_in, source_in_target_out],
            dim=1)
        st_dcn = self.af(self.lin1(st_dcn))
        pred = F.sigmoid(self.lin2(st_dcn)).squeeze()
        return pred


class ICEBERG(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(self, x, edge_index):
        x = self.encoder(x, edge_index)
        return x

    def decode(self, x, edge_index, edge_label_index):
        pred = self.decoder(x, edge_index, edge_label_index)
        return pred
