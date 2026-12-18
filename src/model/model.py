import torch
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_dense_batch

from torch.nn import Linear
import time
import torch.nn as nn

if __package__:
    from .gvp import GVP, GVPConvLayer, LayerNorm
    from .GINv2 import GIN as GeometryEnhancedLipidEncoder
else:
    from gvp import GVP, GVPConvLayer, LayerNorm
    from GINv2 import GIN as GeometryEnhancedLipidEncoder

_FORWARD_DEBUG_ONCE = False


def _dbg(msg):
    print(f"[DEBUG][model.forward] {msg}", flush=True)


def _dbg_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class GNN(torch.nn.Module):
    

    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x


class GeometryEnhancedProteinEncoder(nn.Module):
    '''
    Modified based on https://github.com/drorlab/gvp-pytorch/blob/main/gvp/models.py
    GVP-GNN for Model Quality Assessment as described in manuscript.
    
    Takes in protein structure graphs of type `torch_geometric.data.Data`
    or `torch_geometric.data.Batch` and returns a scalar score for
    each graph in the batch in a `torch.Tensor` of shape [n_nodes]
    
    Should be used with `gvp.data.ProteinGraphDataset`, or with generators
    of `torch_geometric.data.Batch` objects with the same attributes.
    
    :param node_in_dim: node dimensions in input graph, should be
                        (6, 3) if using original features
    :param node_h_dim: node dimensions to use in GVP-GNN layers
    :param node_in_dim: edge dimensions in input graph, should be
                        (32, 1) if using original features
    :param edge_h_dim: edge dimensions to embed to before use
                       in GVP-GNN layers
    :seq_in: if `True`, sequences will also be passed in with
             the forward pass; otherwise, sequence information
             is assumed to be part of input node embeddings
    :param num_layers: number of GVP-GNN layers
    :param drop_rate: rate to use in all dropout layers
    '''

    def __init__(self, node_in_dim, node_h_dim,
                 edge_in_dim, edge_h_dim,
                 seq_in=False, num_layers=3, drop_rate=0.1):
        

        super(GeometryEnhancedProteinEncoder, self).__init__()

        
        if seq_in:
            self.W_s = nn.Embedding(20, 20)
            node_in_dim = (node_in_dim[0] + 20, node_in_dim[1])

        
        self.W_v = nn.Sequential(
            LayerNorm(node_in_dim),
            GVP(node_in_dim, node_h_dim, activations=(None, None))
        )
        self.W_e = nn.Sequential(
            LayerNorm(edge_in_dim),
            GVP(edge_in_dim, edge_h_dim, activations=(None, None))
        )

        self.layers = nn.ModuleList(
            GVPConvLayer(node_h_dim, edge_h_dim, drop_rate=drop_rate)
            for _ in range(num_layers))

        ns, _ = node_h_dim
        self.W_out = nn.Sequential(
            LayerNorm(node_h_dim),
            GVP(node_h_dim, (ns, 0)))

    def forward(self, h_V, edge_index, h_E, seq):
        '''
        :param h_V: tuple (s, V) of node embeddings
        :param edge_index: `torch.Tensor` of shape [2, num_edges]
        :param h_E: tuple (s, V) of edge embeddings
        :param seq: if not `None`, int `torch.Tensor` of shape [num_nodes]
                    to be embedded and appended to `h_V`
        '''
        seq = self.W_s(seq)
        h_V = (torch.cat([h_V[0], seq], dim=-1), h_V[1])
        h_V = self.W_v(h_V)
        h_E = self.W_e(h_E)
        for layer in self.layers:
            h_V = layer(h_V, edge_index, h_E)
        out = self.W_out(h_V)

        return out


def encode_pairwise_distances(d, bin_size=2, bin_min=-1, bin_max=30):
    
    # without compute_mode='donot_use_mm_for_euclid_dist' could lead to wrong result.
    
    
    pair_dis = torch.cdist(d, d, compute_mode='donot_use_mm_for_euclid_dist')
    
    pair_dis[pair_dis > bin_max] = bin_max
    
    pair_dis_bin_index = torch.div(pair_dis - bin_min, bin_size, rounding_mode='floor').long()
    
    pair_dis_one_hot = torch.nn.functional.one_hot(pair_dis_bin_index, num_classes=16)
    return pair_dis_one_hot


class TriangleProteinToCompound(torch.nn.Module):
    

    def __init__(self, embedding_dim=256, c=128, hasgate=True):
        super().__init__()
        self.layernorm = torch.nn.LayerNorm(embedding_dim)
        self.layernorm_c = torch.nn.LayerNorm(c)
        self.hasgate = hasgate
        if hasgate:
            self.gate_linear = Linear(embedding_dim, c)
        self.linear = Linear(embedding_dim, c)
        self.ending_gate_linear = Linear(embedding_dim, embedding_dim)
        self.linear_after_sum = Linear(c, embedding_dim)

    def forward(self, interaction_tensor, protein_distances, lipid_distances, interaction_mask):
        # interaction_tensor of shape b, i, j, embedding_dim, where i is protein dim, j is compound dim.
        # interaction_mask of shape b, i, j, 1
        interaction_tensor = self.layernorm(interaction_tensor)
        if self.hasgate:
            ab = self.gate_linear(interaction_tensor).sigmoid() * self.linear(interaction_tensor) * interaction_mask
        else:
            ab = self.linear(interaction_tensor) * interaction_mask
        g = self.ending_gate_linear(interaction_tensor).sigmoid()
        block1 = torch.einsum("bikc,bkjc->bijc", protein_distances, ab)
        block2 = torch.einsum("bikc,bjkc->bijc", ab, lipid_distances)
        interaction_tensor = g * self.linear_after_sum(self.layernorm_c(block1 + block2)) * interaction_mask
        return interaction_tensor


class DistanceAwareMessagePassing(torch.nn.Module):
    

    # separate left/right edges (block1/block2).
    def __init__(self, embedding_dim=256, c=128):
        
        super().__init__()
        self.layernorm = torch.nn.LayerNorm(embedding_dim)
        self.layernorm_c = torch.nn.LayerNorm(c)

        self.gate_linear1 = Linear(embedding_dim, c)
        self.gate_linear2 = Linear(embedding_dim, c)

        self.linear1 = Linear(embedding_dim, c)
        self.linear2 = Linear(embedding_dim, c)

        self.ending_gate_linear = Linear(embedding_dim, embedding_dim)
        self.linear_after_sum = Linear(c, embedding_dim)

    def forward(self, interaction_tensor, protein_distances, lipid_distances, interaction_mask):
        # interaction_tensor of shape b, i, j, embedding_dim, where i is protein dim, j is compound dim.
        
        interaction_tensor = self.layernorm(interaction_tensor)
        protein_distances = self.layernorm(protein_distances)
        lipid_distances = self.layernorm(lipid_distances)

        
        ab1 = self.gate_linear1(interaction_tensor).sigmoid() * self.linear1(interaction_tensor) * interaction_mask
        ab2 = self.gate_linear2(interaction_tensor).sigmoid() * self.linear2(interaction_tensor) * interaction_mask
        
        protein_distances = self.gate_linear2(protein_distances).sigmoid() * self.linear2(protein_distances)
        lipid_distances = self.gate_linear1(lipid_distances).sigmoid() * self.linear1(lipid_distances)

        
        g = self.ending_gate_linear(interaction_tensor).sigmoid()
        
        block1 = torch.einsum("bikc,bkjc->bijc", protein_distances, ab1)
        block2 = torch.einsum("bikc,bjkc->bijc", ab2, lipid_distances)
        # print(g.shape, block1.shape, block2.shape)
        
        interaction_tensor = g * self.linear_after_sum(self.layernorm_c(block1 + block2)) * interaction_mask
        return interaction_tensor


class Self_Attention(nn.Module):
    

    def __init__(self, hidden_size, num_attention_heads=8, drop_rate=0.5):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.dp = nn.Dropout(drop_rate)
        self.ln = nn.LayerNorm(hidden_size)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, q, k, v, attention_mask=None, attention_weight=None):
        q = self.transpose_for_scores(q)
        k = self.transpose_for_scores(k)
        v = self.transpose_for_scores(v)
        attention_scores = torch.matmul(q, k.transpose(-1, -2))

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        # attention_probs = self.dp(attention_probs)
        if attention_weight is not None:
            attention_weight_sorted_sorted = torch.argsort(torch.argsort(-attention_weight, axis=-1), axis=-1)
            # if self.training:
            #     top_mask = (attention_weight_sorted_sorted<np.random.randint(28,45))
            # else:
            top_mask = (attention_weight_sorted_sorted < 32)
            attention_probs = attention_probs * top_mask
            # attention_probs = attention_probs * attention_weight
            attention_probs = attention_probs / (torch.sum(attention_probs, dim=-1, keepdim=True) + 1e-5)
        # print(attention_probs.shape,v.shape)
        # attention_probs = self.dp(attention_probs)
        outputs = torch.matmul(attention_probs, v)

        outputs = outputs.permute(0, 2, 1, 3).contiguous()
        new_output_shape = outputs.size()[:-2] + (self.all_head_size,)
        outputs = outputs.view(*new_output_shape)
        outputs = self.ln(outputs)
        return outputs


class RowWiseSelfAttention(torch.nn.Module):
    

    # use the protein-compound matrix only.
    def __init__(self, embedding_dim=128, c=32, num_attention_heads=4):
        
        super().__init__()
        
        self.num_attention_heads = num_attention_heads
        
        self.attention_head_size = c
        
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        # self.dp = nn.Dropout(drop_rate)
        # self.ln = nn.LayerNorm(hidden_size)

        
        self.layernorm = torch.nn.LayerNorm(embedding_dim)
        # self.layernorm_c = torch.nn.LayerNorm(c)

        
        self.linear_q = Linear(embedding_dim, self.all_head_size, bias=False)
        self.linear_k = Linear(embedding_dim, self.all_head_size, bias=False)
        self.linear_v = Linear(embedding_dim, self.all_head_size, bias=False)
        # self.b = Linear(embedding_dim, h, bias=False)
        
        self.g = Linear(embedding_dim, self.all_head_size)
        
        self.final_linear = Linear(self.all_head_size, embedding_dim)

    def reshape_last_dim(self, x):
        
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, interaction_tensor, interaction_mask):
        # interaction_tensor of shape b, i, j, embedding_dim, where i is protein dim, j is compound dim.
        # interaction_mask of shape b, i, j
        
        interaction_tensor = self.layernorm(interaction_tensor)
        
        p_length = interaction_tensor.shape[1]
        batch_n = interaction_tensor.shape[0]
        # new_z = torch.zeros(interaction_tensor.shape, device=interaction_tensor.device)

        
        interaction_tensor_i = interaction_tensor
        interaction_mask_i = interaction_mask.view((batch_n, p_length, 1, 1, -1))
        attention_mask_i = (1e9 * (interaction_mask_i.float() - 1.))
        # q, k, v of shape b, j, h, c
        
        q = self.reshape_last_dim(self.linear_q(interaction_tensor_i))  # * (self.attention_head_size**(-0.5))
        k = self.reshape_last_dim(self.linear_k(interaction_tensor_i))
        v = self.reshape_last_dim(self.linear_v(interaction_tensor_i))

        

        logits = torch.einsum('biqhc,bikhc->bihqk', q, k) + attention_mask_i
        weights = nn.Softmax(dim=-1)(logits)
        # weights of shape b, h, j, j
        # attention_probs = self.dp(attention_probs)
        
        weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v)

        
        g = self.reshape_last_dim(self.g(interaction_tensor_i)).sigmoid()
        
        output = g * weighted_avg
        
        new_output_shape = output.size()[:-2] + (self.all_head_size,)
        output = output.view(*new_output_shape)
        # output of shape b, j, embedding.
        # interaction_tensor[:, i] = output
        interaction_tensor = output
        # print(g.shape, block1.shape, block2.shape)
        
        interaction_tensor = self.final_linear(interaction_tensor) * interaction_mask.unsqueeze(-1)
        return interaction_tensor


class InteractionTransition(torch.nn.Module):
    

    # separate left/right edges (block1/block2).
    def __init__(self, embedding_dim=256, n=4):
        
        super().__init__()
        self.layernorm = torch.nn.LayerNorm(embedding_dim)
        self.linear1 = Linear(embedding_dim, n * embedding_dim)
        self.linear2 = Linear(n * embedding_dim, embedding_dim)

    def forward(self, interaction_tensor):
        # interaction_tensor of shape b, i, j, embedding_dim, where i is protein dim, j is compound dim.
        
        interaction_tensor = self.layernorm(interaction_tensor)
        interaction_tensor = self.linear2((self.linear1(interaction_tensor)).relu())
        return interaction_tensor


class GenShin(torch.nn.Module):
    

    def __init__(self, hidden_channels=128, embedding_dim=128, c=128, mode=0, protein_encoder_type=1,
                 lipid_encoder_type=1, num_interaction_layers=5, max_protein_distance=30, readout_mode=2,
                 pretrain=False):
        super().__init__()
        self.interaction_input_norm = torch.nn.LayerNorm(embedding_dim)
        self.max_protein_distance = max_protein_distance
        self.mode = mode
        self.protein_encoder_type = protein_encoder_type
        self.lipid_encoder_type = lipid_encoder_type
        self.num_interaction_layers = num_interaction_layers
        if pretrain and readout_mode != 2:
            raise ValueError("Pretraining requires readout mode 2")
        self.pretrain = pretrain
        self.readout_mode = readout_mode

        
        if protein_encoder_type == 0:
            self.protein_encoder = GNN(hidden_channels, embedding_dim)
            self.lipid_encoder = GNN(hidden_channels, embedding_dim)
            # self.protein_encoder = SAGEConv((-1, -1), embedding_dim)
            # self.lipid_encoder = SAGEConv((-1, -1), embedding_dim)
        if protein_encoder_type == 1:
            self.protein_encoder = GeometryEnhancedProteinEncoder((6, 3), (embedding_dim, 16),
                                              (32, 1), (32, 1), seq_in=True)

        
        if lipid_encoder_type == 0:
            self.lipid_encoder = GNN(hidden_channels, embedding_dim)
        elif lipid_encoder_type == 1:
            self.lipid_encoder = GeometryEnhancedLipidEncoder(input_dim=56, hidden_dims=[128, 56, embedding_dim], edge_input_dim=19,
                                     concat_hidden=False)
            
            # self.lipid_encoder = GeometryEnhancedLipidEncoder(input_dim=56, hidden_dims=[128, 56, embedding_dim], edge_input_dim=18,
            #                          concat_hidden=False)
        
        if mode == 0:
            
            self.protein_distance_embedding = Linear(16, c)
            self.lipid_distance_embedding = Linear(16, c)
            
            self.interaction_message_passing = []
            self.interaction_message_passing = nn.ModuleList(
                [DistanceAwareMessagePassing(embedding_dim=embedding_dim, c=c) for _ in
                 range(num_interaction_layers)])

            
            self.interaction_row_attention = nn.ModuleList(
                [RowWiseSelfAttention(embedding_dim=embedding_dim) for _ in
                 range(num_interaction_layers)])
            
            self.shared_transition = InteractionTransition(embedding_dim=embedding_dim, n=4)

        
        self.distance_head = Linear(embedding_dim, 1)
        self.legacy_readout_energy = Linear(embedding_dim, 1)
        # Both MLPs are added during fine-tuning and absent from pretrained.pt.
        if not self.pretrain:
            self.legacy_readout_mlp = nn.Sequential(
                Linear(embedding_dim, 128),
                nn.GELU(),
                Linear(128, 1),
            )
            self.score_readout_mlp = nn.Sequential(
                Linear(embedding_dim, 256),
                nn.GELU(),
                Linear(256, 256),
                nn.GELU(),
                Linear(256, 128),
                nn.GELU(),
                Linear(128, 1),
            )

        self.legacy_readout_gate = Linear(embedding_dim, 1)
        self.legacy_readout_bias = torch.nn.Parameter(torch.ones(1))
        self.leaky = torch.nn.LeakyReLU()
        self.dropout = nn.Dropout2d(p=0.25)

    def forward(self, data):
        global _FORWARD_DEBUG_ONCE
        dbg = _FORWARD_DEBUG_ONCE
        t0 = time.time()
        if dbg:
            _dbg(
                f"enter | protein_nodes={int(data['protein'].batch.shape[0])} "
                f"compound_nodes={int(data['compound'].batch.shape[0])} "
                f"lipid_distances={tuple(data.compound_pair.shape)}"
            )
        
        if self.protein_encoder_type == 0:
            x = data['protein'].x.float()
            edge_index = data[("protein", "p2p", "protein")].edge_index
            protein_batch = data['protein'].batch
            protein_out = self.protein_encoder(x, edge_index)
        if self.protein_encoder_type == 1:
            nodes = (data['protein']['node_s'], data['protein']['node_v'])
            edges = (data[("protein", "p2p", "protein")]["edge_s"], data[("protein", "p2p", "protein")]["edge_v"])
            protein_batch = data['protein'].batch
            protein_out = self.protein_encoder(nodes, data[("protein", "p2p", "protein")]["edge_index"], edges, data.seq)
        if dbg:
            _dbg_sync()
            _dbg(f"after protein encoder | dt={time.time() - t0:.3f}s | protein_out={tuple(protein_out.shape)}")
        
        if self.lipid_encoder_type == 0:
            compound_x = data['compound'].x.float()
            compound_edge_index = data[("compound", "c2c", "compound")].edge_index
            compound_batch = data['compound'].batch
            compound_out = self.lipid_encoder(compound_x, compound_edge_index)
        elif self.lipid_encoder_type == 1:
            compound_x = data['compound'].x.float()
            compound_edge_index = data[("compound", "c2c", "compound")].edge_index.T
            compound_edge_feature = data[("compound", "c2c", "compound")].edge_attr
            # compound_edge_feature = data[("compound", "c2c", "compound")].edge_attr[:, :19]
            edge_weight = data[("compound", "c2c", "compound")].edge_weight
            compound_batch = data['compound'].batch
            if dbg:
                _dbg(
                    "before compound encoder call | "
                    f"edge_index={tuple(compound_edge_index.shape)} "
                    f"edge_attr={tuple(compound_edge_feature.shape)} "
                    f"edge_weight={tuple(edge_weight.shape)} "
                    f"compound_x={tuple(compound_x.shape)}"
                )
            compound_out = \
                self.lipid_encoder(compound_edge_index, edge_weight, compound_edge_feature, compound_x.shape[0],
                                   compound_x)['node_feature']
        if dbg:
            _dbg_sync()
            _dbg(f"after compound encoder | dt={time.time() - t0:.3f}s | compound_out={tuple(compound_out.shape)}")
        
        # protein_batch version could further process b matrix. better than for loop.
        # protein_out_batched of shape b, n, c
        protein_out_batched, protein_out_mask = to_dense_batch(protein_out, protein_batch)

        compound_out_batched, compound_out_mask = to_dense_batch(compound_out, compound_batch)
        if dbg:
            _dbg_sync()
            _dbg(
                f"after to_dense_batch | dt={time.time() - t0:.3f}s | "
                f"protein_batched={tuple(protein_out_batched.shape)} | "
                f"compound_batched={tuple(compound_out_batched.shape)}"
            )
        
        node_xyz = data.node_xyz
        

        p_coords_batched, p_coords_mask = to_dense_batch(node_xyz, protein_batch)
        # c_coords_batched, c_coords_mask = to_dense_batch(coords, compound_batch)
        
        protein_distances = encode_pairwise_distances(p_coords_batched, bin_size=2, bin_min=-1, bin_max=self.max_protein_distance)
        if dbg:
            _dbg_sync()
            _dbg(f"after protein_distances onehot | dt={time.time() - t0:.3f}s | protein_distances={tuple(protein_distances.shape)}")
        
        # lipid_distances = encode_pairwise_distances(c_coords_batched, bin_size=1, bin_min=-0.5, bin_max=15)

        
        lipid_distances_batched, lipid_distances_batched_mask = to_dense_batch(data.compound_pair, data.compound_pair_batch)
        
        batch_n = lipid_distances_batched.shape[0]
        
        max_compound_size_square = lipid_distances_batched.shape[1]
        
        max_compound_size = int(max_compound_size_square ** 0.5)
        assert (max_compound_size ** 2 - max_compound_size_square) ** 2 < 1e-4

        
        lipid_distances = torch.zeros((batch_n, max_compound_size, max_compound_size, 16)).to(data.compound_pair.device)
        for i in range(batch_n):
            
            one = lipid_distances_batched[i]
            
            compound_size_square = (data.compound_pair_batch == i).sum()
            
            compound_size = int(compound_size_square ** 0.5)
            
            lipid_distances[i, :compound_size, :compound_size] = one[:compound_size_square].reshape(
                (compound_size, compound_size, -1))
        if dbg:
            _dbg_sync()
            _dbg(
                f"after lipid_distances rebuild | dt={time.time() - t0:.3f}s | "
                f"lipid_distances={tuple(lipid_distances.shape)}"
            )

        
        protein_distances = self.protein_distance_embedding(protein_distances.float())
        lipid_distances = self.lipid_distance_embedding(lipid_distances.float())
        # b = torch.einsum("bik,bjk->bij", protein_out_batched, compound_out_batched).flatten()

        
        protein_out_batched = self.interaction_input_norm(protein_out_batched)
        compound_out_batched = self.interaction_input_norm(compound_out_batched)
        # interaction_tensor of shape, b, protein_length, compound_length, channels.

        
        interaction_tensor = torch.einsum("bik,bjk->bijk", protein_out_batched, compound_out_batched)
        interaction_mask = torch.einsum("bi,bj->bij", protein_out_mask, compound_out_mask)
        if dbg:
            _dbg_sync()
            _dbg(f"after interaction_tensor init | dt={time.time() - t0:.3f}s | interaction_tensor={tuple(interaction_tensor.shape)}")
        # interaction_tensor = interaction_tensor * interaction_mask.unsqueeze(-1)
        # print(protein_distances.shape, lipid_distances.shape, b.shape)

        
        if self.mode == 0:
            for _ in range(1):
                
                for i_module in range(self.num_interaction_layers):
                    if dbg:
                        _dbg(f"tri-stack {i_module + 1}/{self.num_interaction_layers} begin")
                    
                    interaction_tensor = interaction_tensor + self.dropout(
                        self.interaction_message_passing[i_module](interaction_tensor, protein_distances, lipid_distances, interaction_mask.unsqueeze(-1)))
                    if dbg:
                        _dbg_sync()
                        _dbg(f"tri-stack {i_module + 1} after triangle | dt={time.time() - t0:.3f}s")
                    
                    interaction_tensor = interaction_tensor + self.dropout(self.interaction_row_attention[i_module](interaction_tensor, interaction_mask))
                    if dbg:
                        _dbg_sync()
                        _dbg(f"tri-stack {i_module + 1} after self-attn | dt={time.time() - t0:.3f}s")
                    
                    interaction_tensor = self.shared_transition(interaction_tensor)
                    if dbg:
                        _dbg_sync()
                        _dbg(f"tri-stack {i_module + 1} after transition | dt={time.time() - t0:.3f}s")
        # batch_dim = interaction_tensor.shape[0]
        

        if self.readout_mode == 0:
            pair_energy = self.legacy_readout_energy(interaction_tensor).squeeze(-1) * interaction_mask
            predicted_score = self.leaky(self.legacy_readout_bias + ((pair_energy).sum(axis=(-1, -2))))
        if self.readout_mode == 1:
            # valid_interaction_tensor = (interaction_tensor * interaction_mask.unsqueeze(-1)).mean(axis=(1, 2))
            valid_interaction_tensor = (interaction_tensor * interaction_mask.unsqueeze(-1)).sum(axis=(1, 2)) / interaction_mask.sum(axis=(1, 2)).unsqueeze(-1)
            predicted_score = self.legacy_readout_energy(valid_interaction_tensor).squeeze(-1)
            # print("interaction_tensor shape", interaction_tensor.shape, "interaction_mask shape", interaction_mask.shape, "valid_interaction_tensor shape",
            #       valid_interaction_tensor.shape, "predicted_score shape", predicted_score.shape)
        if self.readout_mode == 3:
            valid_interaction_tensor = (interaction_tensor * interaction_mask.unsqueeze(-1)).sum(axis=(1, 2)) / interaction_mask.sum(axis=(1, 2)).unsqueeze(-1)
            predicted_score = self.legacy_readout_mlp(valid_interaction_tensor).squeeze(-1)
        if self.readout_mode == 4:
            valid_interaction_tensor = (interaction_tensor * interaction_mask.unsqueeze(-1)).sum(axis=(1, 2)) / interaction_mask.sum(axis=(1, 2)).unsqueeze(-1)
            predicted_score = self.score_readout_mlp(valid_interaction_tensor).squeeze(-1)
        if self.readout_mode == 5:
            b, i, j, c = interaction_tensor.shape
            interaction_tensor_flat = interaction_tensor.reshape(b * i * j, c)
            pair_scores = self.score_readout_mlp(interaction_tensor_flat).reshape(b, i, j)
            pair_scores = pair_scores * interaction_mask
            predicted_score = pair_scores.sum(axis=(1, 2)) / (interaction_mask.sum(axis=(1, 2)) + 1e-8)

        
        if self.readout_mode == 2:
            
            pair_energy = (self.legacy_readout_gate(interaction_tensor).sigmoid() * self.legacy_readout_energy(interaction_tensor)).squeeze(-1) * interaction_mask
            
            predicted_score = self.leaky(self.legacy_readout_bias + ((pair_energy).sum(axis=(-1, -2))))
        if dbg:
            _dbg_sync()
            _dbg(
                f"leave | total_dt={time.time() - t0:.3f}s | out_shape={tuple(predicted_score.shape)} | "
                f"readout_mode={self.readout_mode} | out_requires_grad={bool(predicted_score.requires_grad)}"
            )
            _FORWARD_DEBUG_ONCE = False
        if self.pretrain:
            logits = self.distance_head(interaction_tensor).squeeze(-1)
            # Flatten valid pairs in the same order as the per-graph distance labels.
            distances = logits[interaction_mask].sigmoid() * 10.0
            return distances, predicted_score
        return predicted_score


def build_pretrain_model(mode, logging, device):
    if mode != 0:
        raise ValueError(f"Unsupported pretraining mode: {mode}")
    logging.info("Building GenShin with distance and affinity outputs")
    return GenShin(readout_mode=2, pretrain=True).to(device)


def get_model(mode, logging, device):
    if mode == 0:
        logging.info("5 stack, readout2, pred dis map add self attention and GVP embed, compound model GIN")
        model = GenShin().to(device)
    return model


def get_model_readout_1(mode, logging, device):
    if mode == 0:
        logging.info("5 stack, readout1(pool), pred dis map add self attention and GVP embed, compound model GIN")
        model = GenShin(readout_mode=1).to(device)
    return model


def get_model_readout_3(mode, logging, device):
    if mode == 0:
        logging.info("5 stack, readout3(legacy_readout_mlp), pred dis map add self attention and GVP embed, compound model GIN")
        model = GenShin(readout_mode=3).to(device)
    return model


def get_model_readout_4(mode, logging, device):
    if mode == 0:
        logging.info("5 stack, readout4(score_readout_mlp), pred dis map add self attention and GVP embed, compound model GIN")
        model = GenShin(readout_mode=4).to(device)
    return model


def build_genshin(mode, logging, device):
    if mode == 0:
        logging.info("5 stack, readout5(score_readout_mlp then pool), pred dis map add self attention and GVP embed, compound model GIN")
        model = GenShin(readout_mode=5).to(device)
    return model
