#!/usr/bin/env python
# -*- coding: utf-8 -*-
import numpy as np
from scipy.spatial.distance import pdist, squareform
import time
import GB


def GBFSR(data: np.ndarray) -> np.ndarray:
    n_samples, n_feats = data.shape
    num_mask = np.all((data >= 0) & (data <= 1), axis=0)
    cat_mask = ~num_mask

    num_dist = squareform(pdist(data[:, num_mask])) if num_mask.any() else np.zeros((n_samples, n_samples))
    cat_dist = squareform(pdist(data[:, cat_mask]), metric="hamming") if cat_mask.any() else np.zeros((n_samples, n_samples))

    total_dist = num_dist + cat_dist * np.sum(cat_mask)
    return 1 - total_dist / n_feats


def GBFAD(data: np.ndarray, k: int) -> np.ndarray:
    _, gb_list, _ = GB.getGranularBall(data)
    start_time = time.time()

    gb_centers = np.array([gb[:, :-1].mean(axis=0) for gb in gb_list])
    n_centers = gb_centers.shape[0]
    k = min(k, n_centers - 1)

    sim_mat = GBFSR(gb_centers)
    sim_sorted = np.sort(sim_mat, axis=1)[:, ::-1]
    sim_idx = np.argsort(-sim_mat, kind="stable")
    k_threshold = sim_sorted[:, k]

    fk_nn = np.where(sim_mat >= k_threshold[:, None], sim_mat, 0)
    fk_card = np.sum(fk_nn, axis=1)
    valid_cnt = np.count_nonzero(fk_nn, axis=1)

    gbr_sim = np.minimum(sim_mat, k_threshold[None, :])

    gld = np.zeros(n_centers)
    for i in range(n_centers):
        neighbor_num = min(valid_cnt[i], n_centers - 1)
        sum_sim = np.sum([gbr_sim[i, sim_idx[i, j]] for j in range(1, neighbor_num + 1)])
        gld[i] = sum_sim / fk_card[i] if fk_card != 0 else 0

    gbldd = np.zeros(n_centers)
    for i in range(n_centers):
        neighbor_num = min(valid_cnt[i], n_centers)
        if gld[i] == 0:
            continue
        sum_ratio = np.sum([gld[sim_idx[i, j]] / gld[i] for j in range(1, neighbor_num + 1)])
        gbldd[i] = sum_ratio / fk_card[i]

    anomaly_scores = np.zeros(data.shape[0])
    for idx, gb in enumerate(gb_list):
        sample_ids = gb[:, -1].astype(int)
        anomaly_scores[sample_ids] = gbldd[idx]

    return anomaly_scores