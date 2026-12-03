import torch
import torch.nn as nn
import torch.nn.functional as F

class HemisphericRelationaliInteraction(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # 1. Projection Layers
        # Q for Global, K shared for Left/Right to enforce symmetry constraint
        self.proj_q = nn.Linear(dim, dim)
        self.proj_k = nn.Linear(dim, dim)
        self.proj_v = nn.Linear(dim, dim)

        # For Attention Query transformation
        self.W_q_att = nn.Linear(dim, dim)
        self.W_k_att = nn.Linear(dim, dim)
        self.W_v_att = nn.Linear(dim, dim)

        # 2. Specificity Saliency MLP
        # Input: [K_L, K_R, |K_L - K_R|] -> 3 * dim
        self.mlp_spec = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

        # 3. Gating MLP
        # Input: [Q_base, Z_raw] -> 2 * dim
        self.mlp_gate = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

        self.layer_norm = nn.LayerNorm(dim)
        self.lambda_scale = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, H_W, H_L, H_R):
        """
        Args:
            H_W: Global features [B, D]
            H_L: Left hemisphere features [B, D]
            H_R: Right hemisphere features [B, D]
        Returns:
            H_W_star: Enhanced global features [B, D]
            attn_weights: Attention weights for [Symmetric, Asymmetric] [B, 2] (For Visualization)
        """
        B, D = H_W.shape

        # --- Step 1: Symmetry-Constrained Projection ---
        Q_base = self.proj_q(H_W)
        K_L = self.proj_k(H_L)
        K_R = self.proj_k(H_R)

        # Normalization for stability
        Q_base = F.layer_norm(Q_base, [D])
        K_L = F.layer_norm(K_L, [D])
        K_R = F.layer_norm(K_R, [D])

        # --- Step 2: Construct Symmetric & Asymmetric Memories ---
        K_sym = K_L + K_R
        K_asym = K_L - K_R

        # Stack to form sequence of length 2: [B, 2, D]
        M_key = torch.stack([K_sym, K_asym], dim=1)

        # Project Values
        V_sym = self.proj_v(K_sym)
        V_asym = self.proj_v(K_asym)
        M_val = torch.stack([V_sym, V_asym], dim=1)

        # --- Step 3: Specificity Saliency Mask ---
        # Concatenate L, R, and Abs(Diff) to judge significance
        mask_input = torch.cat([K_L, K_R, torch.abs(K_asym)], dim=-1)
        M_spec = self.mlp_spec(mask_input)

        # --- Step 4: Cross-Hemispheric Attention ---
        Q_att = self.W_q_att(Q_base).unsqueeze(1)
        K_att = self.W_k_att(M_key)
        V_att = self.W_v_att(M_val)
        scores = torch.matmul(Q_att, K_att.transpose(-2, -1)) / (self.dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)

        # Retrieve Knowledge
        Z_raw = torch.matmul(attn_weights, V_att).squeeze(1)

        # --- Step 5: Gated Fusion ---
        # Combine Query context and Retrieved Knowledge
        gate_input = torch.cat([Q_base, Z_raw], dim=-1)
        G_gate = self.mlp_gate(gate_input)

        # Apply masks: Gate (Task dependent) * Spec (Data dependent)
        Z_final = G_gate * (M_spec * Z_raw)

        # Residual Connection with Learnable Scale
        H_W_star = Q_base + self.lambda_scale * self.layer_norm(Z_final)

        return H_W_star, M_spec, K_sym, K_asym


class ReliabilityAwareCollaborativeDecision (nn.Module):
    def __init__(self, hidden_dim, num_classes, gamma=1.0):
        super().__init__()

        self.num_classes = num_classes
        self.gamma = gamma

        self.classifier_G = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        self.classifier_L = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        self.classifier_R = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_classes)
        )

        self.w1 = nn.Linear(hidden_dim, 1)
        self.w2 = nn.Linear(hidden_dim, 1)
        self.w3 = nn.Linear(hidden_dim, 1)

        self.fusion_weights = nn.Parameter(torch.ones(3))

    def entropy(self, p):
        return -torch.sum(p * torch.log(p + 1e-8), dim=-1, keepdim=True)  # [B,1]

    def forward(self, Z_G, Z_L, Z_R):
        """
        输入:
            Z_G, Z_L, Z_R: [B, d]  (graph-level embedding)
        输出:
            y_hat: [B, C]
            beta: [B, 3]
            branch_outputs: dict
        """

        # ===== 1. 分支预测 =====
        y_G = F.softmax(self.classifier_G(Z_G), dim=-1)  # [B, C]
        y_L = F.softmax(self.classifier_L(Z_L), dim=-1)
        y_R = F.softmax(self.classifier_R(Z_R), dim=-1)


        u_G = self.entropy(y_G)
        u_L = self.entropy(y_L)
        u_R = self.entropy(y_R)

        # ===== 3. 可靠性 =====
        r_G = torch.exp(-u_G)
        r_L = torch.exp(-u_L)
        r_R = torch.exp(-u_R)

        # ===== 4. 表征打分 =====
        s_G = self.w1(Z_G)
        s_L = self.w2(Z_L)
        s_R = self.w3(Z_R)

        # ===== 5. 融合打分 =====
        # score_G = s_G + self.gamma * r_G
        # score_L = s_L + self.gamma * r_L
        # score_R = s_R + self.gamma * r_R

        scores = torch.cat([s_G, s_L, s_R], dim=1)
        reliability = torch.cat([r_G, r_L, r_R], dim=1) # [B,3]

        # ===== 6. 权重 β =====
        beta = F.softmax(scores + self.gamma * reliability, dim=1)  # [B,3]

        # ===== 7. 协同融合 =====
        y_stack = torch.stack([y_G, y_L, y_R], dim=1)  # [B,3,C]

        beta_expand = beta.unsqueeze(-1)  # [B,3,1]

        #beta_expand = torch.softmax(self.fusion_weights, dim=0).unsqueeze(-1)
        y_hat = torch.sum(beta_expand * y_stack, dim=1)  # [B,C]

        return y_hat, beta, {
            "y_G": y_G,
            "y_L": y_L,
            "y_R": y_R,
            "u_G": u_G,
            "u_L": u_L,
            "u_R": u_R
        }