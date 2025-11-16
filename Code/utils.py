import json
import math

import torch
import torch_sparse
from torch_geometric.utils import degree
from torch_geometric.utils import to_undirected
import torch_geometric.transforms as T
from tqdm import trange, tqdm
from multiprocessing import Pool
from torch_sparse import SparseTensor
from torch import Tensor
from typing import List, Tuple
from torch_sparse.matmul import spmm_add
import gc
from stopper import EarlyStopping

torch.set_printoptions(profile="full")


def build_stopper(patience, save_path):
    stopper = EarlyStopping(patience=patience, save_path=save_path)
    step = stopper.step
    return step, stopper


def getAdjMatrix(edge_index, nums_node):
    A = torch.zeros(size=[nums_node * nums_node])
    move = torch.tensor([nums_node, 1], dtype=torch.int64)
    move = move @ edge_index.cpu()
    A[move] = 1
    A = torch.reshape(A, (nums_node, nums_node)).to(edge_index.device)
    return A


def set_random_zeros_by_proportion(X, proportion):
    N, F = X.shape
    zero_count = int(N * F * proportion)
    indices = torch.randperm(N * F)[:zero_count]
    X_flat = X.flatten()
    X_flat[indices] = 0
    X_modified = X_flat.view(N, F)
    return X_modified


def elem2spm(number, sizes) -> SparseTensor:
    col = torch.bitwise_and(number, 0xffffffff)
    row = torch.bitwise_right_shift(number, 32)
    return SparseTensor(row=row, col=col, sparse_sizes=sizes).to_device(
        number.device).fill_value_(1.0)


def spm2elem(edge_index: SparseTensor):
    number = torch.bitwise_left_shift(edge_index.storage.row(), 32).add_(edge_index.storage.col())
    return number


def spmoverlap_(adj1: SparseTensor, adj2: SparseTensor) -> SparseTensor:
    assert adj1.sizes() == adj2.sizes()
    element1 = spm2elem(adj1)
    element2 = spm2elem(adj2)
    idx = torch.searchsorted(element1[:-1], element2)
    mask = (element1[idx] == element2)
    retelem = element2[mask]
    return elem2spm(retelem, adj1.sizes())


def overlap(edge_index, edge_label_index, num_nodes):
    spm = SparseTensor.from_edge_index(edge_index=edge_index, sparse_sizes=(num_nodes, num_nodes))
    # source target
    # out out
    adj1 = spm[edge_label_index[0]]
    adj2 = spm[edge_label_index[1]]
    adjoverlap_out_out = spmoverlap_(adj1, adj2)
    # out in
    adj1 = spm[edge_label_index[0]]
    adj2 = spm.t()[edge_label_index[1]]
    adjoverlap_out_in = spmoverlap_(adj1, adj2)
    # in in
    adj1 = spm.t()[edge_label_index[0]]
    adj2 = spm.t()[edge_label_index[1]]
    adjoverlap_in_in = spmoverlap_(adj1, adj2)
    # in out
    adj1 = spm.t()[edge_label_index[0]]
    adj2 = spm[edge_label_index[1]]
    adjoverlap_in_out = spmoverlap_(adj1, adj2)
    return adjoverlap_out_out, adjoverlap_out_in, adjoverlap_in_in, adjoverlap_in_out


def get_homophily_heterophily_basis(edge_index, feat, K):
    num_nodes, dim = feat.shape
    row, col = edge_index
    deg = degree(col, feat.size(0))
    deg_inv_sqrt = deg.pow(-0.5)
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    norm[torch.isinf(norm)] = 0.
    spm = torch.sparse_coo_tensor(edge_index, norm, (num_nodes, num_nodes))
    homophily_features = [feat]
    homophily_basis = feat
    for i in range(1, K + 1):
        homophily_basis = torch.spmm(spm, homophily_basis)
        norm = torch.norm(homophily_basis, dim=0)
        norm = torch.clamp(norm, 1e-8)
        homophily_basis = homophily_basis / norm
        homophily_features.append(homophily_basis)
    del homophily_basis
    gc.collect()
    homophily_features = torch.cat(homophily_features, 1)

    norm = torch.norm(feat, dim=0)
    norm = torch.clamp(norm, 1e-8)
    last = feat / norm
    second = torch.zeros_like(last)
    heterophily_features = [feat]
    for k in range(1, K + 1):
        U_k = spm.matmul(last)
        project_1 = torch.einsum('nd,nd->d', U_k, last)
        project_2 = torch.einsum('nd,nd->d', U_k, second)
        U_k = U_k - (project_1 * last + project_2 * second)
        norm = torch.norm(U_k, dim=0)
        norm = torch.clamp(norm, 1e-8)
        U_k = U_k / norm
        heterophily_features.append(U_k)
        second = last
        last = U_k
    del last, second, spm
    gc.collect()
    heterophily_features = torch.cat(heterophily_features, 1)

    return homophily_features, heterophily_features, dim


def Network_Statistic(data_type, net_scale, net_type):
    if net_type == 'STRING':
        dic = {'hESC500': 0.024, 'hESC1000': 0.021, 'hHEP500': 0.028, 'hHEP1000': 0.024, 'mDC500': 0.038,
               'mDC1000': 0.032, 'mESC500': 0.024, 'mESC1000': 0.021, 'mHSC-E500': 0.029, 'mHSC-E1000': 0.027,
               'mHSC-GM500': 0.040, 'mHSC-GM1000': 0.037, 'mHSC-L500': 0.048, 'mHSC-L1000': 0.045}

        query = data_type + str(net_scale)
        scale = dic[query]
        return scale

    elif net_type == 'Non-Specific':

        dic = {'hESC500': 0.016, 'hESC1000': 0.014, 'hHEP500': 0.015, 'hHEP1000': 0.013, 'mDC500': 0.019,
               'mDC1000': 0.016, 'mESC500': 0.015, 'mESC1000': 0.013, 'mHSC-E500': 0.022, 'mHSC-E1000': 0.020,
               'mHSC-GM500': 0.030, 'mHSC-GM1000': 0.029, 'mHSC-L500': 0.048, 'mHSC-L1000': 0.043}

        query = data_type + str(net_scale)
        scale = dic[query]
        return scale

    elif net_type == 'Specific':
        dic = {'hESC500': 0.164, 'hESC1000': 0.165, 'hHEP500': 0.379, 'hHEP1000': 0.377, 'mDC500': 0.085,
               'mDC1000': 0.082, 'mESC500': 0.345, 'mESC1000': 0.347, 'mHSC-E500': 0.578, 'mHSC-E1000': 0.566,
               'mHSC-GM500': 0.543, 'mHSC-GM1000': 0.565, 'mHSC-L500': 0.525, 'mHSC-L1000': 0.507}

        query = data_type + str(net_scale)
        scale = dic[query]
        return scale

    elif net_type == 'Lofgof':
        dic = {'mESC500': 0.158, 'mESC1000': 0.154}

        query = 'mESC' + str(net_scale)
        scale = dic[query]
        return scale

    else:
        raise ValueError


if __name__ == '__main__':
    x = [[x] for x in range(12)]
    edge_index = [[0, 0, 1, 1, 2, 4, 5, 5],
                  [2, 3, 3, 4, 1, 0, 0, 1]]
    x = torch.tensor(x)
    print(x)
    N = x.shape[0] // 2
    edge_index = torch.tensor(edge_index)
    edge_label_index = [[0],
                        [1]]
    edge_label_index = torch.tensor(edge_label_index)
    adjoverlap_out_out, adjoverlap_out_in, adjoverlap_in_in, adjoverlap_in_out = overlap(edge_index,
                                                                                         edge_label_index,
                                                                                         N)
    # print(adjoverlap_out_out)
    # print(adjoverlap_out_in)
    # print(adjoverlap_in_in)
    # print(adjoverlap_in_out)

    zeros = torch.zeros_like(adjoverlap_out_out.to_dense())
    adjoverlap_out_out_t = torch.cat([zeros, adjoverlap_out_out.to_dense()], dim=1)
    adjoverlap_out_out_t = SparseTensor.from_dense(adjoverlap_out_out_t)
    source_out_target_out = spmm_add(adjoverlap_out_out_t, x)
    adjoverlap_out_in_t = torch.cat([zeros, adjoverlap_out_in.to_dense()], dim=1)
    adjoverlap_out_in_t = SparseTensor.from_dense(adjoverlap_out_in_t)
    adjoverlap_out_in_s = torch.cat([adjoverlap_out_in.to_dense(), zeros], dim=1)
    adjoverlap_out_in_s = SparseTensor.from_dense(adjoverlap_out_in_s)
    source_out_target_in = torch.cat([spmm_add(adjoverlap_out_in_t, x), spmm_add(adjoverlap_out_in_s, x)], dim=1)
    adjoverlap_in_in_s = torch.cat([zeros, adjoverlap_in_in.to_dense()], dim=1)
    adjoverlap_in_in_s = SparseTensor.from_dense(adjoverlap_in_in_s)
    source_in_target_in = spmm_add(adjoverlap_in_in_s, x)
    adjoverlap_in_out_s = torch.cat([adjoverlap_in_out.to_dense(), zeros], dim=1)
    adjoverlap_in_out_s = SparseTensor.from_dense(adjoverlap_in_out_s)
    adjoverlap_in_out_t = torch.cat([zeros, adjoverlap_in_out.to_dense()], dim=1)
    adjoverlap_in_out_t = SparseTensor.from_dense(adjoverlap_in_out_t)
    source_in_target_out = torch.cat([spmm_add(adjoverlap_in_out_s, x), spmm_add(adjoverlap_in_out_t, x)], dim=1)
    print(adjoverlap_out_out_t)
    print(adjoverlap_out_in_t)
    print(adjoverlap_out_in_s)
    print(adjoverlap_in_in_s)
    print(adjoverlap_in_out_s)
    print(adjoverlap_in_out_t)
    print('==================')
    print(source_out_target_out)
    print(source_out_target_in)
    print(source_in_target_in)
    print(source_in_target_out)
