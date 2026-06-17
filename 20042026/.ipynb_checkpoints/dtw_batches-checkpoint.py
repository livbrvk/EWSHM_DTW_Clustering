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


def get_dtw(df, col, dtw_type = 'dtai_fast', feat_type = 'dtwcos'):

    #Deretter denne, men dette funker ikke om det er rå-data....
    matrix = np.vstack(df.groupby('event_label')[col].apply(lambda x: np.array(x)).values)

    if dtw_type == 'dtwcos':
        n_matrix = matrix / np.linalg.norm(matrix, axis = 1)
    else:
        n_matrix = stats.zscore(matrix, axis = 1)

    if dtw_type == 'dtw':
        n = len(n_matrix)
        distance_matrix = np.zeros((n, n))  # Initialize a square matrix of zeros

        # Fill the distance matrix
        for i in range(n):
            for j in range(i, n):  # Start from i to avoid redundant calculations

                distance = dtw(n_matrix[i], n_matrix[j], keep_internals=True).distance
                
                distance_matrix[i, j] = distance
                distance_matrix[j, i] = distance  # Symmetric matrix

    elif dtw_type == 'dtai_fast':
        distance_matrix = dtaidistance.dtw.distance_matrix_fast(n_matrix)

    elif dtw_type == 'fastdtw':
        
        n = len(n_matrix)
        distance_matrix = np.zeros((n, n))  # Initialize a square matrix of zeros

        # Fill the distance matrix
        for i in range(n):
            for j in range(i, n):  # Start from i to avoid redundant calculations
                                
                distance, path = fastdtw(n_matrix[i].reshape(-1,1), n_matrix[j].reshape(-1,1), dist = euclidean)
                
                distance_matrix[i, j] = distance
                distance_matrix[j, i] = distance  # Symmetric matrix
                
    else:
        print(f'{dtw_type} not implemented')

                
    return distance_matrix


# In[ ]:
batch_amts = [16,8,4,2]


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



dtw_dict = {}

for batch_amt in batch_amts:
    print(batch_amt)
    for batch in range(batch_amt):

        dfs = []
        for f in files[int(batch * len(files)/batch_amt) : int((batch+1) * len(files)/batch_amt)]:
            df = pd.read_csv(Path('D://trains', f))
            dfs.append(df)
            
        dfs = pd.concat(dfs, ignore_index = True)   
        
        for col in cols:
        
            print(col)
            start = time.time()
            dtw_mat = get_dtw(dfs, col, feat_type = 'dtwcos')
            #dtw_dict[col] = dtw_mat
            print('finished_dtw...')
            print(time.time() - start)
                
            np.savez(f'D://outputs_full/{col}_batch{batch}_div{batch_amt}_dtwcos.npz', dtw = dtw_mat)

