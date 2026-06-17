#!/usr/bin/env python
# coding: utf-8

# In[7]:


import pandas as pd
import numpy as np
import os
import sklearn.cluster as cluster
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from torchmetrics.clustering import DunnIndex
import torch
from pathlib import Path
import time
# In[8]:




def get_cluster_labels(X, n=2, cluster_method='hac'):

    dist_matrix = X.copy()
    
    if cluster_method == 'hac':
        model = cluster.AgglomerativeClustering(
            n_clusters=n,
            metric='precomputed',
            linkage='average'
        )
        labels = model.fit_predict(dist_matrix)


    elif cluster_method == 'spectral':
        similarity = np.exp(-dist_matrix)
        model = cluster.SpectralClustering(
            n_clusters=n,
            affinity='precomputed',
            random_state=0
        )
        labels = model.fit_predict(similarity)

    elif cluster_method == 'hdbscan':
        model = cluster.HDBSCAN(
            metric='precomputed'
        )
        labels = model.fit_predict(dist_matrix)
        
        
    elif cluster_method == 'optics':
        model = cluster.OPTICS(
        metric = 'precomputed')
        
        labels = model.fit_predict(dist_matrix)

    elif cluster_method == 'aff_prop':
        model = cluster.AffinityPropagation(
            affinity = 'precomputed'
        )
        labels = model.fit_predict(dist_matrix)
        

    return labels


# In[ ]:


path = 'D://outputs_dtwcos'
o_files = os.listdir(path)

c_methods = ['hac', 'spectral']#, 'hdbscan', 'optics', 'aff_prop']


files = [f for f in o_files if 'div1_dtwcos' in f]


full_dict = []
full_lab_dict = {}

for f in files:
    
    df = np.load(Path(path, f))['dtw']

    col = f.split('_')[0]

    X = df.copy()   
    #X = df[col]
    
    for method in c_methods:
        print(f, method)
        
        #Testing for different n's
        for i in range(2,21):
            start = time.time()
            labs = get_cluster_labels(X, n = i, cluster_method = method)
            end = time.time() - start

            #np.fill_diagonal(X,0)

            if len(np.unique(labs))==1:
                s_score, db_score, ch_score, d_index = -100, -100, -100, -100

            else:

                s_score = silhouette_score(X, labs, metric = 'precomputed')
                db_score = davies_bouldin_score(X, labs)
                ch_score = calinski_harabasz_score(X, labs)
                dunn_index = DunnIndex(p = 2)
                d_index = dunn_index(torch.from_numpy(X), torch.from_numpy(labs))

            
            info_dict = {'file' : f,
                         'col' : col,
                         'method' : method,
                         'n_cluster' : len(np.unique(labs)),
                         's_score' : s_score,
                         'db_score' : db_score,
                         'ch_score' : ch_score,
                         'd_index' : d_index,
                         'time' : end}
            
            
            full_dict.append(info_dict)
                       
            np.savez(f'D://labels_clustermethod_benchmark_real//{col}_method{method}_nclust{len(np.unique(labs))}.npz', labs)

full_df = pd.DataFrame(full_dict)
full_df.to_csv('D://clustermethod_benchmark_info.csv', index = False)

