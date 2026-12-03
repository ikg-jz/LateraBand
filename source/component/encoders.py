import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import DenseGINConv,DenseGCNConv,DenseGATConv

class BSTEncoder(nn.Module):
    """
    Revised BSTEncoder for Feature Extraction only.
    Removed the classifier head.
    Outputs Node Embeddings [B, N, hidden_dim] ready for Attention Pooling.
    """
    def __init__(self, in_dim, hidden_dim=64, num_scales=3, mu_range=(0.1, 1.8), sigma_val=0.6, dropout=0.3):
        super().__init__()

        self.num_scales = num_scales
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout

        # 空间尺度参数 (可学习)，初始化为全1，通过softmax学习每个尺度的权重
        self.b_raw = nn.Parameter(torch.ones(num_scales))
        # self.register_buffer('b_raw', torch.ones(num_scales)/num_scales)
        # 高斯核参数，注册缓冲区 (不参与梯度更新，但随模型保存)
        # self.register_buffer("mu", torch.linspace(mu_range[0], mu_range[1], num_scales))
        if num_scales == 1:
            self.register_buffer("mu", torch.tensor([0.95]))
        else:
            self.register_buffer("mu", torch.linspace(mu_range[0], mu_range[1], num_scales))

        # self.register_buffer("mu", torch.tensor([0.3, 1.0]))
        # self.register_buffer("mu", torch.tensor([0.3, 1.6]))
        # self.register_buffer("mu", torch.tensor([1.0, 1.7]))

        self.register_buffer("sigma", torch.ones(num_scales) * sigma_val)

        # 特征投影层
        self.feature_proj = nn.Linear(in_dim, hidden_dim)
        # 投影后的 LayerNorm，增强训练稳定性
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, X, A):
        """
        Args:
            X: Node features [B, N, in_dim]
            A: Adjacency matrix (or normalized Laplacian) [B, N, N]

        Returns:
            node_embeddings: [B, N, hidden_dim]
            scale_weights: [num_scales] (可选返回，用于可视化尺度重要性)
        """

        B, N, d_in = X.shape
        device = A.device

        # 构建单位矩阵 [B, N, N]
        I = torch.eye(N, device=device).unsqueeze(0).expand(B, N, N)

        Z_list = []

        # --- Step 1: 多尺度空间卷积 ---
        for m in range(self.num_scales):
            mu = self.mu[m]
            sigma = self.sigma[m]

            # mu = 1.8
            # sigma = 0.65

            # (L - μI)
            L_shift = A - mu * I

            # -(L - μI)^2 / (2σ^2)
            # 使用 bmm 进行批量矩阵乘法
            L_shift_sq = torch.bmm(L_shift, L_shift)
            B_mat = - L_shift_sq / (2 * sigma ** 2)

            # 矩阵指数e^B，增加鲁棒性处理
            try:
                F_m = torch.linalg.matrix_exp(B_mat)
            except RuntimeError:
                # 如果批量计算失败，退化为循环计算
                F_m_list = [torch.linalg.matrix_exp(b) for b in B_mat]
                F_m = torch.stack(F_m_list, dim=0)

            # F_m @ X : 图信号滤波
            Z_m = torch.bmm(F_m, X)  # [B, N, d_in]
            Z_list.append(Z_m)

        # --- Step 2: 可学习加权融合 ---
        # Z_all: [M, B, N, d_in]
        Z_all = torch.stack(Z_list, dim=0)

        # 计算 alpha: [M] -> softmax -> [M, 1, 1, 1]
        b = F.softmax(self.b_raw, dim=0).view(-1, 1, 1, 1)

        # 加权求和 -> Z_G: [B, N, d_in]
        Z_G = torch.sum(b * Z_all, dim=0)

        # --- Step 3: 特征投影到隐藏维度(增加非线性表达能力) ---
        Z_G = self.feature_proj(Z_G)  # [B, N, hidden_dim]

        # 归一化 + 激活 + Dropout
        Z_G = self.layer_norm(Z_G)
        Z_G = F.gelu(Z_G)
        Z_G = F.dropout(Z_G, p=self.dropout_rate, training=self.training)

        return Z_G, b.squeeze()



class GIN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim,dropout):
        super(GIN, self).__init__()
        self.dropout = dropout
        self.conv1 = DenseGINConv(nn=torch.nn.Linear(input_dim, hidden_dim), eps=0.2, train_eps=True)
        self.conv2 = DenseGINConv(nn=torch.nn.Linear(hidden_dim, hidden_dim), eps=0.2, train_eps=True)

    def forward(self, x, adj):
        x = torch.relu(self.conv1(x, adj))
        x = self.conv2(x, adj)
        return x, None

class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout):
        super(GCN, self).__init__()
        self.gcn1 = DenseGCNConv(in_dim, hidden_dim)
        self.gcn2 = DenseGCNConv(hidden_dim, hidden_dim)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gcn1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gcn2(x, adj)
        x = F.relu(x)
        return x, None


class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout, heads=4):
        super().__init__()
        # 第一层 GAT
        self.gat1 = DenseGATConv(in_dim, hidden_dim, heads=heads)
        # 第二层 GAT
        self.gat2 = DenseGATConv(hidden_dim * heads, hidden_dim, heads=1)
        self.dropout = dropout

    def forward(self, x, adj):
        # 第一层
        h = self.gat1(x, adj)  # (B, N, hidden*heads)
        h = F.elu(h)
        h = F.dropout(h, self.dropout, training=self.training)

        # 第二层
        h = self.gat2(h, adj)  # (B, N, hidden)
        h = F.elu(h)
        h = F.dropout(h, self.dropout, training=self.training)

        return h, None


class ChebyGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, K=3):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = K
        self.weight = nn.Parameter(torch.Tensor(K, in_dim, hidden_dim))

        self.bias = nn.Parameter(torch.Tensor(hidden_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        batch_size, num_nodes, _ = x.shape
        device = x.device

        L = adj
        # 切比雪夫多项式递归
        cheb_polys = []

        # T_0(L) = I, 所以 T_0(L) @ x = x
        T_0 = x  # [batch_size, N, in_channels]
        cheb_polys.append(T_0)

        if self.K > 1:
            # T_1(L) = L, 所以 T_1(L) @ x = L @ x
            T_1 = torch.bmm(L, x)  # [batch_size, N, in_channels]
            cheb_polys.append(T_1)

        # 递归计算高阶项: T_k(L) = 2L @ T_{k-1}(L) - T_{k-2}(L)
        for k in range(2, self.K):
            T_k = 2 * torch.bmm(L, cheb_polys[k - 1]) - cheb_polys[k - 2]
            cheb_polys.append(T_k)

        # 加权求和: sum_{k=0}^{K-1} T_k(L) @ x @ W_k
        out = torch.zeros(batch_size, num_nodes, self.hidden_dim, device=device)
        for k in range(self.K):
            # [batch_size, N, in_channels] @ [in_channels, out_channels]
            out += torch.matmul(cheb_polys[k], self.weight[k])

        if self.bias is not None:
            out += self.bias

        return out, None