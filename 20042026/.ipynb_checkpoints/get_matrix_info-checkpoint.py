#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import sklearn.cluster as cluster
import os
from pathlib import Path
from sklearn.metrics import silhouette_score


# In[2]:


def get_cluster_labels(dist_matrix, n = 2):
    
    model = cluster.AgglomerativeClustering(
            n_clusters=n,
            metric='precomputed',
            linkage='average'
        )
    labels = model.fit_predict(dist_matrix)
    
    return labels



# In[ ]:


path = 'output'
o_files = os.listdir(path)

files = [f for f in o_files if 'div2' in f]



full_dict = []
for file in files:
    
    df = np.load(Path(path, f))
    
    for col in df.files:
        
        X = df[col]
        
        labels = get_cluster_labels(X)
        
        s_score = silhouette_score(X, labels, metric = 'precomputed')
        
        info_dict = {'filename' : file,
                    'silhouette_score' : s_score,
                    'dtw' : X,
                    'cluster_labels' : labels,
                    'column' : col}
        
        full_dict.append(info_dict)
np.savez('label_comparison_rq4.npz',**full_dict)   
       

