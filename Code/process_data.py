import pandas as pd

root = "./data/single-cell/"
species = "mouse/"
cell = "mHSC-L"
expressiondata = "ExpressionData.csv"
network_name = "STRING-network.csv"
# Non-specific-ChIP-seq-network.csv  STRING-network.csv
data_path = root + species + cell + "/" + expressiondata
network_path = root + species + network_name
save_path = root + species + cell + "/" +cell + "-" + network_name

data = pd.read_csv(data_path, header=0, usecols=[0])
print(data.index)
name_set = set()
for idx, name in data.iterrows():
    name_set.add(name.item())

network_idx = []

whole_network = pd.read_csv(network_path, header=0, usecols=["Gene1", "Gene2"])
print(whole_network.index)
for i in whole_network.index:
    g1, g2 = whole_network.iloc[i]
    if g1 in name_set and g2 in name_set:
        network_idx.append(i)

network = whole_network.iloc[network_idx]
print(network)

network.to_csv(save_path, index=False)

