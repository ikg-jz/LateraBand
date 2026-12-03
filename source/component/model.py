from .encoders import GIN,GCN,BSTEncoder,ChebyGCN,GAT
from .module import HemisphericRelationaliInteraction, ReliabilityAwareCollaborativeDecision
from .readout import *

class BrainDiagnosticModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, encoder, pool_type, num_scales, mu_range, sigma_val, num_classes, dropout):
        super(BrainDiagnosticModel, self).__init__()

        encoder_class = {'GCN': GCN, 'GIN': GIN, 'GAT':GAT,'CHEBYGCN':ChebyGCN,'BSTENCODER': BSTEncoder}[encoder.upper()]
        if encoder_class.__name__ == 'BSTEncoder':
            self.enc_G, self.enc_L, self.enc_R = (
            encoder_class(in_dim, hidden_dim, num_scales, mu_range, sigma_val, dropout) for _ in range(3))
        elif encoder_class.__name__ == 'GAT':
            self.enc_G, self.enc_L, self.enc_R = (encoder_class(in_dim, hidden_dim, dropout, heads = 4) for _ in range(3))
        elif encoder_class.__name__ == 'ChebyGCN':
            self.enc_G, self.enc_L, self.enc_R = (encoder_class(in_dim, hidden_dim, K = 3) for _ in range(3))
        else:
            self.enc_G, self.enc_L, self.enc_R = (encoder_class(in_dim, hidden_dim, dropout) for _ in range(3))

        self.HRI = HemisphericRelationaliInteraction(hidden_dim)

        if pool_type == 'attention':
            self.pool_func = AttentionPool(hidden_dim)
        else:
            self.pool_func = GeneralReadout(mode=pool_type)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

        self.RACD = ReliabilityAwareCollaborativeDecision(hidden_dim, num_classes, gamma=1)


    def forward(self, X_W, A_W, X_L, A_L, X_R, A_R):
        emb_W, b_W = self.enc_G(X_W, A_W)
        emb_L, b_L = self.enc_L(X_L, A_L)
        emb_R, b_R = self.enc_R(X_R, A_R)

        g_W,socres_weights_W = self.pool_func(emb_W)
        g_L,socres_weights_L = self.pool_func(emb_L)
        g_R,socres_weights_R = self.pool_func(emb_R)

        g_W_enhanced, M_spec, K_sym, K_asym = self.HRI(g_W, g_L, g_R)

        y_hat, beta, aux =  self.RACD(g_W_enhanced,g_L,g_R)

        return y_hat, {
            'beta': beta,
            'socres_weights_W': socres_weights_W,
            'socres_weights_L': socres_weights_L,
            'socres_weights_R': socres_weights_R,
            "y_G": aux['y_G'],
            "y_L": aux['y_L'],
            "y_R": aux['y_R'],
            "u_G": aux['u_G'],
            "u_L": aux['u_L'],
            "u_R": aux['u_R'],
            'b_W': b_W,
            'b_L': b_L,
            'b_R': b_R,
            'M_spec': M_spec,
            'K_sym':K_sym,
            'K_asym':K_asym,
            'g_W':g_W,
            'g_W_enhanced':g_W_enhanced,
            'X_W': X_W.mean(dim=1)
        }