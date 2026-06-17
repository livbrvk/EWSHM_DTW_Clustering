import numpy as np
import pandas as pd
import os
from pathlib import Path

files = os.listdir('D://trains')

col = 'event_label'

dfs = []
for f in files:
    df = pd.read_csv(Path('D://trains', f))

    dfs.append(df)

dfs = pd.concat(dfs, ignore_index = True)

matrix = np.vstack(dfs.groupby('event_label')[col].apply(lambda x: np.array(x)).values)
event_mapping = pd.DataFrame({'event_label' : matrix[:,0]})

event_mapping.to_csv('classification_files/idx_to_event_pedelta.csv')