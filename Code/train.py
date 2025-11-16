import argparse
import json
import random

import numpy as np
import torch
import torch.nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, f1_score, accuracy_score
from load_data import getPygData
import torch_geometric.transforms as T
from model import ICEBERG, Encoder, DirectedCommonNeighborDecoder
from torch_geometric.utils import to_undirected
from utils import build_stopper
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.utils import add_self_loops

np.set_printoptions(suppress=True)


def train():
    model.train()
    tmp_dataset = TensorDataset(train_data.edge_label_index.t(), train_data.edge_label.t())
    loader = DataLoader(tmp_dataset, batch_size=args.batch_size, shuffle=True)
    total_loss = 0.0
    for edge_label_index, edge_label in loader:
        x = model.encode(train_data.x, train_data.edge_index)
        pred = model.decode(x, train_data.edge_index, edge_label_index.t())
        recon_loss = bceloss(pred, edge_label)
        optimizer.zero_grad()
        recon_loss.backward()
        optimizer.step()
        total_loss += recon_loss.item()
    return total_loss


@torch.no_grad()
def val():
    model.eval()
    x = model.encode(val_data.x, val_data.edge_index)
    pred = model.decode(x, val_data.edge_index, val_data.edge_label_index)
    roc = roc_auc_score(val_data.edge_label.cpu(), pred.detach().cpu())
    ap = average_precision_score(val_data.edge_label.cpu(), pred.detach().cpu())
    return roc, ap


@torch.no_grad()
def test():
    model.eval()
    x = model.encode(test_data.x, test_data.edge_index)
    pred = model.decode(x, test_data.edge_index, test_data.edge_label_index)
    roc = roc_auc_score(test_data.edge_label.cpu(), pred.detach().cpu())
    ap = average_precision_score(test_data.edge_label.cpu(), pred.detach().cpu())
    return roc, ap


parser = argparse.ArgumentParser()
parser.add_argument('--runs', type=int, default=10)
parser.add_argument('--epochs', type=int, default=1000)
parser.add_argument('--K', type=int, default=2)
parser.add_argument('--save_path', type=str, default='../Save/save.pt')
parser.add_argument('--encode_hid', type=int, default=64)
parser.add_argument('--encode_out', type=int, default=16)
parser.add_argument('--model_lr', type=float, default=0.005)
# Lofgof Non-Specific STRING 0.01
# Specific 0.005
parser.add_argument('--tau', type=float, default=0.7)
parser.add_argument('--patience', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=8192)
parser.add_argument('--first_seed', type=int, default=46548712)
parser.add_argument('--early_stop', type=bool, default=True)
parser.add_argument('--cell', type=str, default='hESC', help='cell type')
parser.add_argument('--net', type=str, default='Specific', help='network type')
parser.add_argument('--num', type=str, default='1000', help='network scale')
args = parser.parse_args()
# hESC hHEP mDC mESC mHSC-E mHSC-GM mHSC-L
# Specific Lofgof Non-Specific STRING
rocs = []
aps = []
for run in range(args.runs):
    seed = args.first_seed + run
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_path = f'../Dataset/Benchmark Dataset/{args.net} Dataset/{args.cell}/TFs+{args.num}/BL--ExpressionData.csv'
    train_set_path = f"../Data/{args.net}/{args.cell} {args.num}/Train_set.csv"
    val_set_path = f"../Data/{args.net}/{args.cell} {args.num}/Validation_set.csv"
    test_set_path = f"../Data/{args.net}/{args.cell} {args.num}/Test_set.csv"
    train_data, val_data, test_data = getPygData(feat_path, train_set_path, val_set_path, test_set_path)
    if torch.cuda.is_available():
        train_data = train_data.cuda()
        val_data = val_data.cuda()
        test_data = test_data.cuda()
    print(train_data)
    encoder = Encoder(train_data.x.shape[1], args.encode_hid, args.encode_out, args.K, args.tau)
    decoder = DirectedCommonNeighborDecoder(args.encode_out)
    model = ICEBERG(encoder, decoder)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.model_lr)
    save_path = f'../Save/{args.net}_{args.cell}_{args.num}.pt'
    stopper_step, stopper = build_stopper(args.patience, save_path)
    bceloss = torch.nn.BCELoss()
    bceloss = bceloss.to(device)
    best_roc = 0
    for epoch in range(1, 1 + args.epochs):
        loss = train()
        roc, ap = val()
        if args.early_stop and epoch >= 0:
            if stopper_step(roc, model):
                break
        print(f"Epoch:{epoch} train_loss= {loss} roc_score={roc} ap_score= {ap}")
    checkpoint = torch.load(save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    roc, ap = test()
    print(f"roc_score={roc}, ap_score={ap}")
    rocs.append(roc)
    aps.append(ap)
    ret = [np.mean(rocs), np.std(rocs), np.mean(aps), np.std(aps)]
    print(ret)
    print('=========================================')
