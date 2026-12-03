import argparse
import os
import random
import time
import torch.nn as nn
import numpy as np
import torch

import utils.baseUtils as baseUtils

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn import metrics
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset, Subset

from utils import get_logger, FunctionalBrainNetwork
from component import BrainDiagnosticModel, entropy_loss, consistency_loss, extract_hemi_subnet

logger = get_logger()

def parse_float_tuple(s):
    try:
        parts = s.split(',')
        if len(parts) != 2:
            raise argparse.ArgumentTypeError("Range must have exactly two values (min,max).")
        return float(parts[0]), float(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError("Range values must be floats (e.g., 0.1,1.8).")

def set_env(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['PYTHONHASHSEED'] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(model, train_loader, val_loader, device, criterion, optimizer, args, fold):
    ckpt_path = os.path.join(
        baseUtils.make_pretrained_dirs(os.getcwd()),
        f'fold_{fold}.pt'
    )

    best, patience_cnt = -1, 0
    for epoch in range(args.epochs):
        model.train()
        all_pred, all_label = [], []
        epoch_loss = 0
        for batch in train_loader:
            X_W, A_W, X_L, A_L, X_R, A_R, y = batch
            X_W, A_W = X_W.to(device), A_W.to(device)
            X_L, A_L = X_L.to(device), A_L.to(device)
            X_R, A_R = X_R.to(device), A_R.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            out, aux = model(X_W, A_W, X_L, A_L, X_R, A_R)

            if aux is None:
                loss_reg = 0
            else:
                loss_reg = args.lamba1 * entropy_loss(aux) + args.lamba2 * consistency_loss(aux, y.long())

            loss = criterion(out, y.long()) + loss_reg

            loss.backward()
            optimizer.step()

            pred = out.argmax(dim=1)
            all_pred.extend(pred.cpu().numpy())
            all_label.extend(y.cpu().numpy())
            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        val_acc, val_f1, val_auc, val_sen, val_spe,bacc,_ = evaluate(model, val_loader, device)

        train_acc = metrics.accuracy_score(all_label, all_pred)

        logger.info(f'(Train) | Fold = {fold + 1}, Epoch={epoch + 1}, loss={epoch_loss:.4f}, '
                    f'train_acc={(train_acc * 100):.2f}, val_acc={(val_acc * 100):.2f}, '
                    f'val_f1={(val_f1 * 100):.2f}, val_auc={(val_auc * 100):.2f}, '
                    f'val_sen={(val_sen * 100):.2f}, val_spe={(val_spe * 100):.2f}')

        if val_acc > best:
            best = val_acc
            patience_cnt = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_cnt += 1

        if patience_cnt >= args.patience:
            logger.info(f'Early stopping at epoch {epoch+1}')
            break

    model.load_state_dict(torch.load(ckpt_path,weights_only=True))
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_prob, all_pred, all_label = [], [], []

    for batch in loader:
        X_W, A_W, X_L, A_L, X_R, A_R, y = batch
        X_W, A_W = X_W.to(device), A_W.to(device)
        X_L, A_L = X_L.to(device), A_L.to(device)
        X_R, A_R = X_R.to(device), A_R.to(device)
        y = y.to(device)

        out, aux = model(X_W, A_W, X_L, A_L, X_R, A_R)

        prob = torch.softmax(out, dim=1)[:, 1]
        pred = out.argmax(dim=1)

        all_prob.extend(prob.cpu().numpy())
        all_pred.extend(pred.cpu().numpy())
        all_label.extend(y.cpu().numpy())
    acc, f1, auc, sen, spe, bacc = baseUtils.calculate_all_metrics(all_label, all_pred, all_prob)
    return acc, f1, auc, sen, spe,bacc, {'all_prob':all_prob, 'all_pred':all_pred, 'all_label':all_label}


def main(args):
    set_env(args.seed)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    dataset_obj = FunctionalBrainNetwork(path=args.path, balance_weights=False, normalized='sys')
    features, adj, labels = dataset_obj.get_data()

    L_adj, L_features, R_adj, R_features = extract_hemi_subnet(adj, features, exclude_vermis=False)

    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(adj),
        torch.from_numpy(L_features),
        torch.from_numpy(L_adj),
        torch.from_numpy(R_features),
        torch.from_numpy(R_adj),
        torch.from_numpy(labels).long()
    )

    logger.info(
        f"Dataset loaded: {len(dataset)} samples, "
        f"R_feat: {R_features.shape}, L_feat: {L_features.shape}, "
        f"labels: {np.unique(labels)}"
    )

    skf = StratifiedKFold(n_splits=args.k_fold_splits, shuffle=True, random_state=args.seed)
    results = {k: [] for k in ['acc', 'f1', 'auc', 'sen', 'spe','bacc', 'predictions']}
    results_path = os.path.join(baseUtils.make_pretrained_dirs(os.getcwd()), f'results.npy')
    for fold, (trainval_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        logger.info(f"\n===== Fold {fold + 1}/{args.k_fold_splits} =====")

        # ---------- train / val split ----------
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=args.val_ratio, random_state=args.seed
        )

        train_val_labels = labels[trainval_idx]
        tv_indices = np.arange(len(trainval_idx))
        tv_train_idx, tv_val_idx = next(sss.split(tv_indices, train_val_labels))

        # 映射回原始索引
        train_idx = trainval_idx[tv_train_idx]
        val_idx = trainval_idx[tv_val_idx]

        train_set = Subset(dataset, train_idx)
        val_set = Subset(dataset, val_idx)
        test_set = Subset(dataset, test_idx)

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

        model = BrainDiagnosticModel(
            in_dim=features.shape[2],
            hidden_dim=args.hidden,
            encoder=args.encoder,
            pool_type=args.pool_type,
            num_scales = args.num_scales,
            mu_range = args.mu_range,
            sigma_val = args.sigma_val,
            num_classes=int(labels.max()) + 1,
            dropout=args.dropout,
        ).to(device)

        # class-balanced loss
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(labels[trainval_idx]),
            y=labels[trainval_idx]
        )
        class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        model = train(model, train_loader, val_loader, device, criterion, optimizer, args, fold)

        acc, f1, auc, sen, spe,bacc, predictions  = evaluate(model, test_loader, device)

        results['acc'].append(acc)
        results['f1'].append(f1)
        results['auc'].append(auc)
        results['sen'].append(sen)
        results['spe'].append(spe)
        results['bacc'].append(bacc)
        results['predictions'].append(predictions)
        logger.success(f'(Test) Fold {fold + 1} | acc: {acc*100:.2f}, f1: {f1*100:.2f}, auc: {auc*100:.2f}, '
                       f'sen: {sen*100:.2f}, spe: {spe*100:.2f}')


    logger.success('\n===== Final Results =====')
    logger.info(results)
    np.save(results_path, results)
    for k, v in results.items():
        if k != 'predictions':
            logger.success(f'{k}: {np.mean(v)*100:.2f} ± {np.std(v)*100:.2f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disables CUDA training.')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU device ID to use (default: 0).')
    parser.add_argument('--seed', type=int, default=123,
                        help='Random seed for reproducibility.')
    parser.add_argument('--epochs', type=int, default=1000,
                        help='Maximum number of training epochs.')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=0.0005,
                        help='Weight decay (L2 regularization).')
    parser.add_argument('--hidden', type=int, default=32,
                        help='Number of hidden units in GCN layers.')
    parser.add_argument('--dropout', type=float, default=0.6,
                        help='Dropout rate (1 - keep probability).')
    parser.add_argument('--batch_size', type=int, default=24,
                        help='Batch size for training.')
    parser.add_argument('--patience', type=int, default=30,
                        help='Early stopping patience (number of epochs).')
    parser.add_argument('--k_fold_splits', type=int, default=5,
                        help='Number of folds for Stratified K-Fold cross-validation.')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='Ratio of validation set split from training data for early stopping.')
    #------------------------------Model-specific parameters--------------------------------
    parser.add_argument('--encoder', type=str, default='BSTEncoder',
                        help='Encoder selection, GCN, GIN, GAT, ChebyGCN, BSTEncoder, et al.')
    parser.add_argument('--pool_type', type=str, default='attention',
                        help='Pool selection, mean, max, attention, et al.')
    parser.add_argument('--num_scales', type=int, default=3,
                        help='Pool selection, mean, max, attention, et al.')
    parser.add_argument('--mu_range', type=parse_float_tuple, default=(0.2, 1.8),
                        help='Pool selection, mean, max, attention, et al.')
    parser.add_argument('--sigma_val', type=float, default=0.59,
                        help='Pool selection, mean, max, attention, et al.')
    parser.add_argument('--lamba1', type=float, default=0.9,
                        help='Entropy function loss weighting.')
    parser.add_argument('--lamba2', type=float, default=1,
                        help='Pool selection, mean, max, attention, et al.')
    #------------------------------dataset--------------------------------------
    parser.add_argument('--path', type=str, default='E:/baselineplace/LateraBand-main/dataset/abide.npy',
                        help='Path to the dataset file.')

    args = parser.parse_args()

    logger.info("==== Training Started ====")
    logger.info("Model / training parameters:\n{}".format(args.__dict__))

    # Measure total runtime
    start_time = time.time()
    main(args)
    elapsed = time.time() - start_time

    logger.info("==== Training Finished ====")
    logger.info("Total runtime: {:.2f} seconds ({:.2f} minutes)".format(elapsed, elapsed / 60))