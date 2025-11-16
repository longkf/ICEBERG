import argparse

import pandas as pd
import torch
from torch_geometric.data import Data


def getPygData(feat_path, train_set_path, val_set_path, test_set_path):
    gene = []
    feat = pd.read_csv(feat_path, header=0)
    for i in range(0, feat.shape[0]):
        tmp = feat.iloc[i].tolist()[1:]
        gene.append(tmp)
    feat = torch.tensor(gene, dtype=torch.float32)

    edge_index = []
    edge = pd.read_csv(train_set_path, header=0)
    for i in range(0, edge.shape[0]):
        if edge.iloc[i].tolist()[-1] == 1:
            tmp = edge.iloc[i].tolist()[1:3]
            edge_index.append(tmp)
    edge_index = torch.tensor(edge_index).t()
    # edge_index = torch.tensor(edge_index)
    # num = int(edge_index.shape[0] * 0.5)
    # perm = torch.randperm(edge_index.size(0))
    # idx = perm[:num]
    # edge_index = edge_index[idx].t()

    cols = pd.read_csv(train_set_path, header=0, names=['TF', 'Target', 'Label'])
    TF = cols['TF'].tolist()
    Target = cols['Target'].tolist()
    label = cols['Label'].tolist()
    TF = torch.tensor(TF)
    Target = torch.tensor(Target)
    train_edge_label_index = torch.vstack([TF, Target])
    train_label = torch.tensor(label, dtype=torch.float32)

    cols = pd.read_csv(val_set_path, header=0, names=['TF', 'Target', 'Label'])
    TF = cols['TF'].tolist()
    Target = cols['Target'].tolist()
    label = cols['Label'].tolist()
    TF = torch.tensor(TF)
    Target = torch.tensor(Target)
    val_edge_label_index = torch.vstack([TF, Target])
    val_label = torch.tensor(label, dtype=torch.float32)

    cols = pd.read_csv(test_set_path, header=0, names=['TF', 'Target', 'Label'])
    TF = cols['TF'].tolist()
    Target = cols['Target'].tolist()
    label = cols['Label'].tolist()
    TF = torch.tensor(TF)
    Target = torch.tensor(Target)
    test_edge_label_index = torch.vstack([TF, Target])
    test_label = torch.tensor(label, dtype=torch.float32)

    train_data = Data(x=feat, edge_index=edge_index, edge_label_index=train_edge_label_index, edge_label=train_label)
    val_data = Data(x=feat, edge_index=edge_index, edge_label_index=val_edge_label_index, edge_label=val_label)
    test_data = Data(x=feat, edge_index=edge_index, edge_label_index=test_edge_label_index, edge_label=test_label)
    return train_data, val_data, test_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cell', type=str, default='mHSC-L', help='cell type')
    parser.add_argument('--net', type=str, default='STRING', help='network type')
    parser.add_argument('--num', type=int, default=500, help='network scale')
    args = parser.parse_args()
    feat_path = '../Dataset/Benchmark Dataset/' + args.net + ' ' + 'Dataset/' + args.cell + '/TFs+' + str(
        args.num) + '/BL--ExpressionData.csv'
    train_set_path = '../Data/' + args.net + '/' + args.cell + ' ' + str(args.num) + '/Train_set.csv'
    val_set_path = '../Data/' + args.net + '/' + args.cell + ' ' + str(args.num) + '/Validation_set.csv'
    test_set_path = '../Data/' + args.net + '/' + args.cell + ' ' + str(args.num) + '/Test_set.csv'
    train_data, val_data, test_data = getPygData(feat_path, train_set_path, val_set_path, test_set_path)
    print(train_data)
    print(val_data)
    print(test_data)