
def extract_hemi_subnet(adj, features, exclude_vermis=False):

    L_adj = adj[:, ::2, ::2].copy()
    L_features = features[:, ::2, :].copy()

    R_adj = adj[:, 1::2, 1::2].copy()
    R_features = features[:, 1::2, :].copy()

    if exclude_vermis:
        L_features = L_features[:, :-4, :]
        L_adj =  L_adj[:, :-4, :-4]
        R_features = R_features[:, :-4, :]
        R_adj = R_adj[:, :-4, :-4]

    return L_adj, L_features, R_adj, R_features
