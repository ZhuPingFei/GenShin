import torch
#from metrics import *
import numpy as np
import pandas as pd
import scipy.spatial
from torch_geometric.data import Data
from torch_geometric.data import HeteroData
import torch.nn.functional as F
from tqdm import tqdm


def read_pdbbind_data(fileName):
    '''
    预处理中从PDBbind里面读取数据
    '''
    with open(fileName) as f:
        a = f.readlines()
    '''
    a为file读行的形式
    '''
    info = []
    for line in a:
        '''
        如果行以#开头，则不读
        最开头的注释是以#开头的
        '''
        if line[0] == '#':
            continue
        '''
        文件里//后面是分子的名字，先分出分子
        '''
        lines, ligand = line.split('//')
        '''
        对于前半部分
        分出pdb号、resolution溶解度、year年份、affinity亲和度、raw（是什么标准计算而来的。比如kikd这种）
        '''
        pdb, resolution, year, affinity, raw = lines.strip().split('  ')
        '''
        对于分子
        取括号里面内容，即分子名
        
        strip删掉换行符
        切割括号
        即切左括号，取括号后
        切右括号，取括号前
        '''
        ligand = ligand.strip().split('(')[1].split(')')[0]
        # print(lines, ligand)
        info.append([pdb, resolution, year, affinity, raw, ligand])
    '''
    info每次append上一个组装的列表
    这个列表的列表又变为df格式，加上列名赋值回去
    '''
    info = pd.DataFrame(info, columns=['pdb', 'resolution', 'year', 'affinity', 'raw', 'ligand'])
    '''
    astype强制转换类型
    '''
    info.year = info.year.astype(int)
    info.affinity = info.affinity.astype(float)
    return info


def compute_dis_between_two_vector(a, b):
    return (((a - b) ** 2).sum()) ** 0.5


def get_protein_edge_features_and_index(protein_edge_index, protein_edge_s, protein_edge_v, keepNode):
    '''
    根据保留的节点，重新打包

    protein_edge_index: 边的index
    protein_edge_s: 边的标量嵌入
    protein_edge_v: 边的矢量嵌入
    keepNode: 保留哪些节点

    看不懂
    ？？？
    '''
    # protein
    input_edge_list = []
    input_protein_edge_feature_idx = []
    '''
    新节点
    
    返回沿给定轴的元素的累积和。
    >>> a = np.array([[1,2,3], [4,5,6]])
    >>> a
    array([[1, 2, 3],
        [4, 5, 6]])
    >>> np.cumsum(a)
    array([ 1,  3,  6, 10, 15, 21])
    
    然后广播-1
    '''
    new_node_index = np.cumsum(keepNode) - 1
    '''
    找出保留的边
    
    边个数的向量，值01（反推的）
    ？？？
    '''
    keepEdge = keepNode[protein_edge_index].min(axis=0)
    new_edge_inex = new_node_index[protein_edge_index]
    input_edge_idx = torch.tensor(new_edge_inex[:, keepEdge], dtype=torch.long)
    '''
    取边的标量和矢量的嵌入
    '''
    input_protein_edge_s = protein_edge_s[keepEdge]
    input_protein_edge_v = protein_edge_v[keepEdge]
    return input_edge_idx, input_protein_edge_s, input_protein_edge_v


def get_keepNode(com, protein_node_xyz, n_node, pocket_radius, use_whole_protein,
                 use_compound_com_as_pocket, add_noise_to_com, chosen_pocket_com):
    '''
    get_keepNode
    获得保留的节点
    '''
    '''
    com: 配体中心
    protein_node_xyz: 蛋白质节点坐标
    n_node: 蛋白质节点个数
    pocket_radius: 20，蛋白质的半径
    use_whole_protein: 都是false

    use_compound_com_as_pocket:
    有区分
    蛋白质是True，蛋白质中心、口袋是false
    应该意思是拿什么作为中心，如果是整个蛋白质就是配体中心做中心
    否则就是蛋白质中心或者口袋

    add_noise_to_com:5

    chosen_pocket_com:
    蛋白质为none，蛋白质中心是蛋白质中心的坐标，口袋是口袋中心的坐标
    '''
    '''
    use_whole_protein都是false
    进else
    '''
    if use_whole_protein:
        keepNode = np.ones(n_node, dtype=bool)
    else:
        '''
        全0的向量mask
        如果是蛋白质。use_compound_com_as_pocket = true
        进下面if
        '''
        keepNode = np.zeros(n_node, dtype=bool)
        # extract node based on compound COM.
        if use_compound_com_as_pocket:
            '''
            对于蛋白质
            1、对于node的坐标加噪声
            2、计算蛋白质的node和com配体中心的距离
            3、如果大于20A，则keepNode对应位置为0，小于20A则1
            
            这样确定了哪些蛋白质节点是要的（对于输入蛋白质来说）
            '''
            if add_noise_to_com:
                com = com + add_noise_to_com * (2 * np.random.rand(*com.shape) - 1)
            for i, node in enumerate(protein_node_xyz):
                dis = compute_dis_between_two_vector(node, com)
                keepNode[i] = dis < pocket_radius
    '''
    上面是蛋白质
    下面是蛋白质中心和口袋
    chosen_pocket_com = 其坐标（蛋白质中心和口袋）
    '''
    if chosen_pocket_com is not None:
        '''
        全0
        1、取中心的一个坐标（其实只有一个，for一遍而已）
        2、加噪声
        3、计算蛋白质节点和坐标距离
        4、如果大于20A，则keepNode对应位置为0，小于20A则1
        
        这样确定了哪些蛋白质节点是要的（对于输入蛋白质中心和输入口袋来说）
        '''
        another_keepNode = np.zeros(n_node, dtype=bool)
        for a_com in chosen_pocket_com:
            if add_noise_to_com:
                a_com = a_com + add_noise_to_com * (2 * np.random.rand(*a_com.shape) - 1)
            for i, node in enumerate(protein_node_xyz):
                dis = compute_dis_between_two_vector(node, a_com)
                another_keepNode[i] |= dis < pocket_radius
        keepNode |= another_keepNode
    return keepNode


def construct_data_from_graph_gvp(protein_node_xyz, protein_seq, protein_node_s,
                                  protein_node_v, protein_edge_index, protein_edge_s, protein_edge_v,
                                  coords, compound_node_features, input_atom_edge_list,
                                  input_atom_edge_attr_list, includeDisMap=True, contactCutoff=8.0, pocket_radius=20,
                                  interactionThresholdDistance=10, compoundMode=1,
                                  add_noise_to_com=None, use_whole_protein=False, use_compound_com_as_pocket=True,
                                  chosen_pocket_com=None):
    '''
    把所有要的分量那进来
    '''
    '''
    蛋白质节点个数n_node
    分子节点个数n_compound_node
    '''
    n_node = protein_node_xyz.shape[0]
    n_compound_node = coords.shape[0]
    '''
    分子的中心
    '''
    # centroid instead of com. 
    com = coords.mean(axis=0)
    '''
    get_keepNode
    处理，只保留部分节点
    
    use_whole_protein都是false
    use_compound_com_as_pocket有区分
    蛋白质是True，蛋白质中心、口袋是false
    应该意思是拿什么作为中心，如果是整个蛋白质就是配体中心做中心
    否则就是蛋白质中心或者口袋
    
    add_noise_to_com = 5
    chosen_pocket_com
    蛋白质为none，蛋白质中心是蛋白质中心的坐标，口袋是口袋中心的坐标
    '''
    '''
    keepNode
    n_node维的向量，值为01
    '''
    keepNode = get_keepNode(com, protein_node_xyz.numpy(), n_node, pocket_radius, use_whole_protein,
                            use_compound_com_as_pocket, add_noise_to_com, chosen_pocket_com)
    '''
    如果保留的节点数小于5
    则 keepNode[:100] = True
    直接加入前100个即可
    ？？？
    '''
    if keepNode.sum() < 5:
        # if only include less than 5 residues, simply add first 100 residues.
        keepNode[:100] = True
    '''
    取保留的节点的坐标
    '''
    input_node_xyz = protein_node_xyz[keepNode]
    '''
    看不懂内部函数
    这里获得input的边的信息
    '''
    input_edge_idx, input_protein_edge_s, input_protein_edge_v = get_protein_edge_features_and_index(protein_edge_index,
                                                                                                     protein_edge_s,
                                                                                                     protein_edge_v,
                                                                                                     keepNode)
    '''
    此处，把蛋白质的input做了调整
    现在是全新的节点和边的编号
    '''

    '''
    构建data这个数据
    '''
    # construct graph data.
    data = HeteroData()

    '''
    根据新蛋白质节点坐标和配体坐标
    计算距离接触图
    根据距离计算y
    contactCutoff=8.0
    '''
    # only if your ligand is real this y_contact is meaningful.
    dis_map = scipy.spatial.distance.cdist(input_node_xyz.cpu().numpy(), coords)
    y_contact = dis_map < contactCutoff


    '''
    根据最外面的默认值一路传进来
    includeDisMap = true
    '''
    if includeDisMap:
        # treat all distance above 10A as the same.
        '''
        大于10A的都改成10A
        展平
        这里，dis_map变成了向量，跟训练数据里面看到的一样
        '''
        dis_map[dis_map > interactionThresholdDistance] = interactionThresholdDistance
        data.dis_map = torch.tensor(dis_map, dtype=torch.float).flatten()

    '''
    赋值
    蛋白质相关的都通关keepnode来做新的
    '''
    # additional information. keep records.
    data.node_xyz = input_node_xyz
    data.coords = torch.tensor(coords, dtype=torch.float)
    data.y = torch.tensor(y_contact, dtype=torch.float).flatten()
    data.seq = protein_seq[keepNode]
    '''
    赋值一些特别的格式
    '''
    data['protein'].node_s = protein_node_s[keepNode]  # [num_protein_nodes, num_protein_feautre]
    data['protein'].node_v = protein_node_v[keepNode]
    data['protein', 'p2p', 'protein'].edge_index = input_edge_idx
    data['protein', 'p2p', 'protein'].edge_s = input_protein_edge_s
    data['protein', 'p2p', 'protein'].edge_v = input_protein_edge_v

    '''
    compoundMode == 1
    加入各自compoud的嵌入
    
    这里在做edgeslist的时候，只取了前两个
    '''
    if compoundMode == 0:
        data['compound'].x = torch.tensor(compound_node_features,
                                          dtype=torch.bool)  # [num_compound_nodes, num_compound_feature]
        data['compound', 'c2c', 'compound'].edge_index = torch.tensor(input_atom_edge_list,
                                                                      dtype=torch.long).t().contiguous()
        c2c = torch.tensor(input_atom_edge_attr_list, dtype=torch.long)
        data['compound', 'c2c', 'compound'].edge_attr = F.one_hot(c2c - 1,
                                                                  num_classes=1)  # [num_edges, num_edge_features]
    elif compoundMode == 1:
        data['compound'].x = compound_node_features
        data['compound', 'c2c', 'compound'].edge_index = input_atom_edge_list[:, :2].long().t().contiguous()
        data['compound', 'c2c', 'compound'].edge_weight = torch.ones(input_atom_edge_list.shape[0])
        data['compound', 'c2c', 'compound'].edge_attr = input_atom_edge_attr_list
    return data, input_node_xyz, keepNode


def my_affinity_criterion(y_pred, y, mask, decoy_gap=1.0):
    '''
    论文里面带有余裕的计算结合位点和非结合位点loss
    然后mean

    y_pred和y是所有的蛋白质片段的图的预测值
    根据mask取不同部位的不同的计算方法然后赋值对应的mask的地方
    '''
    affinity_loss = torch.zeros(y_pred.shape).to(y_pred.device)
    affinity_loss[mask] = (((y_pred - y) ** 2)[mask])
    affinity_loss[~mask] = (((y_pred - (y - decoy_gap)).relu()) ** 2)[~mask]
    return affinity_loss.mean()

#
# def evaulate(data_loader, model, criterion, device, saveFileName=None):
#     y_list = []
#     y_pred_list = []
#     batch_loss = 0.0
#     for data in data_loader:
#         data = data.to(device)
#         y_pred = model(data)
#         with torch.no_grad():
#             loss = criterion(y_pred, data.y)
#         batch_loss += len(y_pred) * loss.item()
#         y_list.append(data.y)
#         y_pred_list.append(y_pred.sigmoid().detach())
#         # torch.cuda.empty_cache()
#     y = torch.cat(y_list)
#     y_pred = torch.cat(y_pred_list)
#     metrics = {"loss": batch_loss / len(y_pred)}
#     metrics.update(myMetric(y_pred, y))
#     if saveFileName:
#         torch.save((y, y_pred), saveFileName)
#     return metrics


def is_ligand_pocket(pdb):
    if len(pdb) == 4:
        return True
    else:
        return False


def select_pocket_by_predicted_affinity(info):
    info['is_ligand_pocket'] = info.pdb.apply(lambda x: is_ligand_pocket(x))
    pdb_to_num_contact = info.query("is_ligand_pocket").set_index("pdb")['num_contact'].to_dict()
    info['base_pdb'] = info.pdb.apply(lambda x: x.split("_")[0])
    info['native_num_contact'] = info.base_pdb.apply(lambda x: pdb_to_num_contact[x])
    info['cover_contact_ratio'] = info['num_contact'] / info['native_num_contact']
    use_whole_protein_list = set(info.base_pdb.unique()) - set(info.query("not is_ligand_pocket").base_pdb)
    # assume we don't know the true ligand binding site.
    selected = info.query("not is_ligand_pocket or (base_pdb in @use_whole_protein_list)").sort_values(['base_pdb',
                                                                                                        'affinity_pred']).groupby(
        "base_pdb").tail(1).sort_values("index").reset_index(drop=True)
    return selected


def compute_numpy_rmse(x, y):
    return np.sqrt(((x - y) ** 2).mean())


def extract_list_from_prediction(info, y, y_pred, selected=None, smiles_to_mol_dict=None,
                                 coords_generated_from_smiles=False):
    idx = 0
    y_list = []
    y_pred_list = []
    for i, line in info.iterrows():
        n_protein = line['p_length']
        n_compound = line['c_length']
        n_y = n_protein * n_compound
        if selected is None or (i in selected['index'].values):
            y_pred_list.append(y_pred[idx:idx + n_y].reshape(n_protein, n_compound))
            y_list.append(y[idx:idx + n_y].reshape(n_protein, n_compound))
        idx += n_y
    d = (y_list, y_pred_list)
    return d


# def evaulate_with_affinity(data_loader, model, criterion, affinity_criterion, relative_k, device, pred_dis=False,
#                            info=None, saveFileName=None, use_y_mask=False, skip_y_metrics_evaluation=False):
#     y_list = []
#     y_pred_list = []
#     affinity_list = []
#     affinity_pred_list = []
#     real_y_mask_list = []
#     p_length_list = []
#     c_length_list = []
#
#     batch_loss = 0.0
#     affinity_batch_loss = 0.0
#     for data in tqdm(data_loader):
#         protein_ptr = data['protein']['ptr']
#         p_length_list += [int(protein_ptr[ptr] - protein_ptr[ptr - 1]) for ptr in range(1, len(protein_ptr))]
#         compound_ptr = data['compound']['ptr']
#         c_length_list += [int(compound_ptr[ptr] - compound_ptr[ptr - 1]) for ptr in range(1, len(compound_ptr))]
#
#         data = data.to(device)
#         y_pred, affinity_pred = model(data)
#         y = data.y
#         dis_map = data.dis_map
#         if use_y_mask:
#             y_pred = y_pred[data.real_y_mask]
#             y = y[data.real_y_mask]
#             dis_map = dis_map[data.real_y_mask]
#         with torch.no_grad():
#             if pred_dis:
#                 contact_loss = criterion(y_pred, dis_map) if len(dis_map) > 0 else torch.tensor([0]).to(dis_map.device)
#             else:
#                 contact_loss = criterion(y_pred, y) if len(y) > 0 else torch.tensor([0]).to(y.device)
#                 y_pred = y_pred.sigmoid()
#             affinity_loss = relative_k * affinity_criterion(affinity_pred, data.affinity)
#             loss = contact_loss + affinity_loss
#         batch_loss += len(y_pred) * contact_loss.item()
#         affinity_batch_loss += len(affinity_pred) * affinity_loss.item()
#         y_list.append(y)
#         y_pred_list.append(y_pred.detach())
#         affinity_list.append(data.affinity)
#         affinity_pred_list.append(affinity_pred.detach())
#         real_y_mask_list.append(data.real_y_mask)
#         # torch.cuda.empty_cache()
#     y = torch.cat(y_list)
#     y_pred = torch.cat(y_pred_list)
#     if pred_dis:
#         y_pred = torch.clip(1 - (y_pred / 10.0), min=1e-6, max=0.99999)
#         # we define 8A as the cutoff for contact, therefore, contact_threshold will be 1 - 8/10 = 0.2
#         threshold = 0.2
#
#     real_y_mask = torch.cat(real_y_mask_list)
#     affinity = torch.cat(affinity_list)
#     affinity_pred = torch.cat(affinity_pred_list)
#     if saveFileName:
#         torch.save((y, y_pred, affinity, affinity_pred), saveFileName)
#
#     metrics = {"loss": batch_loss / len(y_pred) + affinity_batch_loss / len(affinity_pred)}
#     metrics.update({"y loss": (batch_loss / len(y_pred))})
#     metrics.update({"affinity loss": (affinity_batch_loss / len(affinity_pred))})
#     if info is not None:
#         # print(affinity, affinity_pred)
#         info['affinity'] = affinity.cpu().numpy()
#         info['affinity_pred'] = affinity_pred.cpu().numpy()
#         selected = select_pocket_by_predicted_affinity(info)
#         result = {}
#         real_affinity = 'real_affinity' if 'real_affinity' in selected.columns else 'affinity'
#         # result['Pearson'] = selected['affinity'].corr(selected['affinity_pred'])
#         result['Pearson'] = selected[real_affinity].corr(selected['affinity_pred'])
#         result['RMSE'] = compute_numpy_rmse(selected[real_affinity], selected['affinity_pred'])
#
#         native_y = y[real_y_mask].bool()
#         native_y_pred = y_pred[real_y_mask]
#         native_auroc = torchmetrics.functional.auroc(native_y_pred, native_y)
#         result['native_auroc'] = native_auroc
#
#         info['p_length'] = p_length_list
#         info['c_length'] = c_length_list
#         y_list, y_pred_list = extract_list_from_prediction(info, y.cpu(), y_pred.cpu(), selected=selected,
#                                                            smiles_to_mol_dict=None, coords_generated_from_smiles=False)
#         selected_y = torch.cat([y.flatten() for y in y_list]).long()
#         selected_y_pred = torch.cat([y_pred.flatten() for y_pred in y_pred_list])
#         selected_auroc = torchmetrics.functional.auroc(selected_y_pred, selected_y)
#         result['selected_auroc'] = selected_auroc
#
#         for i in [90, 80, 50]:
#             # cover ratio, CR.
#             result[f'CR_{i}'] = (selected.cover_contact_ratio > i / 100).sum() / len(selected)
#         metrics.update(result)
#     if not skip_y_metrics_evaluation:
#         metrics.update(myMetric(y_pred, y, threshold=threshold))
#     metrics.update(affinity_metrics(affinity_pred, affinity))
#     return metrics


# def evaulate_affinity_only(data_loader, model, criterion, affinity_criterion, relative_k, device, info=None,
#                            saveFileName=None, use_y_mask=False):
#     y_list = []
#     y_pred_list = []
#     affinity_list = []
#     affinity_pred_list = []
#     batch_loss = 0.0
#     affinity_batch_loss = 0.0
#     for data in tqdm(data_loader):
#         data = data.to(device)
#         y_pred, affinity_pred = model(data)
#         y = data.y
#         if use_y_mask:
#             y_pred = y_pred[data.real_y_mask]
#             y = y[data.real_y_mask]
#         with torch.no_grad():
#             contact_loss = criterion(y_pred, y) if len(y) > 0 else torch.tensor([0]).to(y.device)
#             affinity_loss = relative_k * affinity_criterion(affinity_pred, data.affinity)
#             loss = contact_loss + affinity_loss
#         batch_loss += len(y_pred) * contact_loss.item()
#         affinity_batch_loss += len(affinity_pred) * affinity_loss.item()
#
#         affinity_list.append(data.affinity)
#         affinity_pred_list.append(affinity_pred.detach())
#         # torch.cuda.empty_cache()
#
#     affinity = torch.cat(affinity_list)
#     affinity_pred = torch.cat(affinity_pred_list)
#     if saveFileName:
#         torch.save((None, None, affinity, affinity_pred), saveFileName)
#     metrics = {"loss": affinity_batch_loss / len(affinity_pred)}
#     if info is not None:
#         # print(affinity, affinity_pred)
#         info['affinity'] = affinity.cpu().numpy()
#         info['affinity_pred'] = affinity_pred.cpu().numpy()
#         selected = select_pocket_by_predicted_affinity(info)
#         result = {}
#         real_affinity = 'real_affinity' if 'real_affinity' in selected.columns else 'affinity'
#         # result['Pearson'] = selected['affinity'].corr(selected['affinity_pred'])
#         result['Pearson'] = selected[real_affinity].corr(selected['affinity_pred'])
#         result['RMSE'] = compute_numpy_rmse(selected[real_affinity], selected['affinity_pred'])
#         for i in [90, 80, 50]:
#             # cover ratio, CR.
#             result[f'CR_{i}'] = (selected.cover_contact_ratio > i / 100).sum() / len(selected)
#         metrics.update(result)
#
#     metrics.update(affinity_metrics(affinity_pred, affinity))
#
#     return metrics
