#!/usr/bin/env python
# coding: utf-8

# In[23]:


import pandas as pd
import numpy as np
from pathlib import Path
import os

from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from torchmetrics.clustering import DunnIndex
from sklearn.cluster import AgglomerativeClustering

import torch

# In[7]:


path = Path('D://batches')


batch_amts = [1,2,4,8,16]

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



full_info_dict = [] 

for batch in batch_amts:
    print(batch)
    
    for col in cols:
                
        for epoch in range(batch):

            file = f'{col}_batch{epoch}_div{batch}_dtwcos.npz'

            df = np.load(Path(path, file))['dtw']
                        
            cluster = AgglomerativeClustering(n_clusters=2, metric = 'precomputed', linkage = 'average')
            
            labels = cluster.fit_predict(df)
            np.savez(f'D://labels_batch_benchmark//{col}_batch{epoch}_div{batch}_labels.npz', labels = labels)
            
            s_score = silhouette_score(df, labels, metric = 'precomputed')
            db_score = davies_bouldin_score(df, labels)
            ch_score = calinski_harabasz_score(df, labels)
            dunn_index = DunnIndex(p = 2)
            d_index = dunn_index(torch.from_numpy(df), torch.from_numpy(labels))

            info_dict = {
                'col' : col,
                'div' : batch,
                'batch' : epoch,
                's_score' : s_score,
                 'db_score' : db_score,
                 'ch_score' : ch_score,
                 'd_index' : d_index,
            }
            
            full_info_dict.append(info_dict)

            
full_df = pd.DataFrame(full_info_dict)
full_df.to_csv('D://batch_benchmark_info.csv', index = False)      
