#!/usr/bin/env python
# coding: utf-8

# In[4]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path


# In[2]:


import dtaidistance
from scipy.spatial.distance import euclidean
#from fastdtw import fastdtw
from scipy import stats

import dtaidistance
from scipy.spatial.distance import euclidean
import time
#from fastdtw import fastdtw


def get_dtw(df, col, feat_type = 'dtwcos'):

    #Deretter denne, men dette funker ikke om det er rå-data....
    matrix = np.vstack(df.groupby('event_label')[col].apply(lambda x: np.array(x)).values)

    if feat_type == 'dtwcos':
        n_matrix = matrix / np.linalg.norm(matrix, axis = 1, keepdims = True)
    else:
        n_matrix = stats.zscore(matrix, axis = 1)

    distance_matrix = dtaidistance.dtw.distance_matrix_fast(n_matrix)
                
    return distance_matrix

# In[ ]:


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

dfs = []
for f in files:
    df = pd.read_csv(Path('D://trains', f))

    dfs.append(df)

dfs = pd.concat(dfs, ignore_index = True)


dtw_dict = {}
for col in cols:

    print(col)
    start = time.time()
    dtw_mat = get_dtw(dfs, col, feat_type = 'dtwcos')
    #dtw_dict[col] = dtw_mat
    print('finished_dtw...')
    print(time.time() - start)
        
    np.savez(f'D://outputs_dtwcos/{col}_batch1_div1_dtwcos.npz', dtw = dtw_mat)

