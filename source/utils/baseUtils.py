import os
from sklearn import metrics
from sklearn.metrics import confusion_matrix


def make_pretrained_dirs(current_dir):
    pretrained_dir = os.path.join(current_dir, 'pretrained')
    if not os.path.exists(pretrained_dir):
        os.makedirs(pretrained_dir)
    return pretrained_dir


# {'weighted', 'binary', 'macro', 'micro', 'samples'}
def calculate_all_metrics(y_true, y_pred, y_prob):
    acc = metrics.accuracy_score(y_true, y_pred)
    f1 = metrics.f1_score(y_true, y_pred, pos_label=1, average='macro')
    auc = metrics.roc_auc_score(y_true, y_prob)
    balanced_acc = metrics.balanced_accuracy_score(y_true, y_pred)
    sensitivity = metrics.recall_score(y_true, y_pred, pos_label=1, average='binary')

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    return acc, f1, auc, sensitivity, specificity,balanced_acc