from sklearn.metrics import v_measure_score, adjusted_rand_score, accuracy_score
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
import numpy as np
import torch


def cluster_acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    u = linear_sum_assignment(w.max() - w)
    ind = np.concatenate([u[0].reshape(u[0].shape[0], 1), u[1].reshape([u[0].shape[0], 1])], axis=1)
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size


def purity(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels) + 1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster] = winner

    return accuracy_score(y_true, y_voted_labels)


def evaluate(label, pred):
    nmi = v_measure_score(label, pred)
    ari = adjusted_rand_score(label, pred)
    acc = cluster_acc(label, pred)
    pur = purity(label, pred)
    return nmi, ari, acc, pur


def generate_pseudo_labels(h_mlp1_list, class_num, device):
    H_mlp1 = torch.cat(h_mlp1_list, dim=1).cpu().numpy()
    kmeans = KMeans(n_clusters=class_num, n_init=100, random_state=42)
    P = kmeans.fit_predict(H_mlp1)
    return torch.from_numpy(P).to(device)


def valid(model, device, dataset, view, data_size, class_num, eval_h=False, epoch=None, return_features=False):
    test_loader = DataLoader(
        dataset,
        batch_size=data_size,
        shuffle=False,
    )

    for batch_idx, (xs, y, _) in enumerate(test_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        labels = y.cpu().detach().numpy().squeeze()

    with torch.no_grad():
        if hasattr(model, 'network'):
            xrs, zs, rs, H, h_mlp1_list, H_mlp1, q_list = model(xs)
            P = generate_pseudo_labels(h_mlp1_list, class_num, device)
        else:
            xrs, zs, rs, H = model(xs)
            h_mlp1_list = None
            q_list = None
            P = None

    if eval_h and h_mlp1_list is not None:
        print("Clustering results on MLP1 features of each view:")
        for v in range(view):
            kmeans = KMeans(n_clusters=class_num, n_init=100)
            y_pred = kmeans.fit_predict(h_mlp1_list[v].cpu().numpy())
            nmi, ari, acc, pur = evaluate(labels, y_pred)
            print('ACC{} = {:.4f} NMI{} = {:.4f} PUR{}={:.4f}'.format(v + 1, acc,
                                                                                     v + 1, nmi,
                                                                                     v + 1, pur))

        print("Clustering results on low-level features of each view:")
        for v in range(view):
            kmeans = KMeans(n_clusters=class_num, n_init=100)
            y_pred = kmeans.fit_predict(zs[v].cpu().numpy())
            nmi, ari, acc, pur = evaluate(labels, y_pred)
            print('ACC{} = {:.4f} NMI{} = {:.4f} PUR{}={:.4f}'.format(v + 1, acc,
                                                                                     v + 1, nmi,

                                                                                     v + 1, pur))

        print("Clustering results on view-consensus features of each view:")
        for v in range(view):
            kmeans = KMeans(n_clusters=class_num, n_init=100)
            y_pred = kmeans.fit_predict(rs[v].cpu().numpy())
            nmi, ari, acc, pur = evaluate(labels, y_pred)
            print('ACC{} = {:.4f} NMI{} = {:.4f} PUR{}={:.4f}'.format(v + 1, acc,
                                                                                     v + 1, nmi,
                                                                                     v + 1, pur))

    kmeans = KMeans(n_clusters=class_num, n_init=100)
    y_pred = kmeans.fit_predict(H.cpu().numpy())
    nmi, ari, acc, pur = evaluate(labels, y_pred)
    if epoch is not None:
        print('Fast-time-scale backward: ACC = {:.4f} NMI = {:.4f} PUR={:.4f}'.format(acc, nmi, pur))
    else:
        print('Fast-time-scale backward: ACC = {:.4f} NMI = {:.4f} PUR={:.4f}'.format(acc, nmi, pur))

    if return_features:
        return acc, nmi, pur, h_mlp1_list, H_mlp1, q_list, P
    return acc, nmi, pur