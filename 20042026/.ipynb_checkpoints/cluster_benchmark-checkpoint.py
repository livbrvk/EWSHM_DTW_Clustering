import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path
import time

from scipy import stats

import dtaidistance
from scipy.spatial.distance import euclidean, pdist, squareform

from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering

from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from torchmetrics.clustering import DunnIndex

import torch


def get_feat(df, col, feat_type = 'dtw'):

    #Deretter denne, men dette funker ikke om det er rå-data....
    matrix = np.vstack(df.groupby('event_label')[col].apply(lambda x: np.array(x)).values)
    
    n_matrix = stats.zscore(matrix, axis = 1)

    if feat_type == 'dtw':
        #distance_matrix = dtaidistance.dtw.distance_matrix_fast(n_matrix)
        distance_matrix = np.load(Path('D://outputs_dtw', f'{col}_batch1_div1_dtw.npz'))['dtw']

    elif feat_type == 'dtwcos':
        distance_matrix = np.load(Path('D://outputs_dtwcos', f'{col}_batch1_div1_dtwcos.npz'))['dtw']
        
    elif feat_type == 'euclidean':
        distance_matrix = squareform(pdist(n_matrix, metric='euclidean'))
        
    elif feat_type == 'cosine':
        distance_matrix = squareform(pdist(n_matrix, metric='cosine'))
        
    elif feat_type == 'pca':
        pca = PCA(n_components = 0.95)
        distance_matrix = pca.fit_transform(n_matrix)
           
    elif feat_type == 'raw':
        distance_matrix = n_matrix.copy()

                
    return distance_matrix


def get_cluster_labels(dist_matrix, n=2, feat_type = 'dtw'):
    
    if feat_type in ('pca', 'raw'):
        
        hac = AgglomerativeClustering(n_clusters = n)
        
    else:
        
        hac = AgglomerativeClustering(n_clusters = n, metric = 'precomputed', linkage = 'average')
        
    labels = hac.fit_predict(dist_matrix)
    
    return labels
                       

files = os.listdir('D://trains')

cols = ['SG1_CH_1 CH=4_vanersborg',
 'SG2_CH_2 CH=5_vanersborg',
 'SG3_CH_3 CH=6_vanersborg',
 'SG4_CH_4 CH=7_vanersborg',
 'SG5_CH_5 CH=8_vanersborg',
 'SG6_CH_6 CH=9_vanersborg',
 'SG7_CH_7 CH=10_vanersborg',
 'SG8_CH_8 CH=11_vanersborg',
 'Acc1_CH_1 CH=23_vanersborg',
 'Acc2_CH_2 CH=24_vanersborg',
 'Acc3_CH_3 CH=25_vanersborg',
 'Acc4_CH_4 CH=26_vanersborg',
 'Acc5_CH_5 CH=27_vanersborg',
 'Ink_CH_8 CH=30_vanersborg']

feats = ['cosine', 'euclidean', 'raw', 'dtw', 'pca', 'dtwcos']

dfs_list = []
for f in files:
    
    df = pd.read_csv(Path('D://trains', f))

    dfs_list.append(df)

dfs = pd.concat(dfs_list, ignore_index = True)


full_info_dict = []
for col in cols:
    print(col)
    for feat in feats:
        start = time.time()
        dist_matrix = get_feat(dfs, col, feat_type = feat)
        time_feat = time.time() - start
        for n in range(2,6):

            start = time.time()
            lab = get_cluster_labels(dist_matrix, n=n, feat_type = feat)
            time_clust = time.time() - start

            np.savez(f'D://labels_clusterfeat_benchmark//{col}_{feat}_nclust{n}.npz', labels = lab)

            if (feat == 'pca') or (feat == 'raw'):
                s_score = silhouette_score(dist_matrix, lab)
            else:
                s_score = silhouette_score(dist_matrix, lab, metric = 'precomputed')
            db_score = davies_bouldin_score(dist_matrix, lab)
            ch_score = calinski_harabasz_score(dist_matrix, lab)
            dunn_index = DunnIndex(p = 2)
            d_index = dunn_index(torch.from_numpy(dist_matrix), torch.from_numpy(lab))
                    

            info_dict = {
                'col' : col,
                'feat' : feat,
                'n_cluster' : n,
                'time_feat' : time_feat,
                'time_clust' : time_clust,
                's_score' : s_score,
                 'db_score' : db_score,
                 'ch_score' : ch_score,
                 'd_index' : d_index,
            }
            
            full_info_dict.append(info_dict)


full_df = pd.DataFrame(full_info_dict)
full_df.to_csv('D://cluster_benchmark_info.csv', index = False)            


#Iterating through the different batches
"""for i in range(1,5):
    dfs_list = []
    
    for f in files[int((i-1)*(len(files)/4)):int(i*(len(files)/4))]:
        
        df = pd.read_csv(Path('trains', f))

        dfs_list.append(df)
    
    dfs = pd.concat(dfs_list, ignore_index = True)
    
    #Iterating through the different columns. Also need to iterate through the different metrics
    feat_allcols = {}
    cluster_allcols = {}
    time_feat_allcols = {}
    time_clust_allcols = {}
    for col in cols:
        
        feat_dict = {}
        cluster_dict = {}
        time_feat_dict = {}
        time_clust_dict = {}
        for feat in feats:
            
            start = time.time()
            dist_matrix = get_feat(dfs, col, feat_type = feat)
            time_spent = time.time() - start
            
            time_feat_dict[feat] = time_spent
            
            
            feat_dict[feat] = dist_matrix
            
            per_feat_clusterdict = {}
            per_clust_timedict = {}
            
            for n in range(2,6):
                start = time.time()
                lab = get_cluster_labels(dist_matrix, n=n, feat_type = feat)
                time_spent = time.time() - start
                
                per_clust_timedict[n] = time_spent                
                per_feat_clusterdict[n] = lab 

                
            time_clust_dict[feat] = per_clust_timedict
            cluster_dict[feat] = per_feat_clusterdict
        
        time_clust_allcols[col] = time_clust_dict
        time_feat_allcols[col] = time_feat_dict    
        feat_allcols[col] = feat_dict
        cluster_allcols[col] = cluster_dict                     
        
    np.savez(f'output_feat/batch{i}_feat.npz', **feat_allcols)
    np.savez(f'output_clust/batch{i}_cluster.npz', **cluster_allcols)
    np.savez(f'output_time/batch{i}_time_feat.npz', **time_feat_allcols)
    np.savez(f'output_time/batch{i}_time_cluster.npz', **time_clust_allcols)"""