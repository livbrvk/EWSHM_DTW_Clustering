#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import tqdm
from itertools import islice, chain
import unicodedata


# In[22]:


class GetData:
    
    """
    Class that returns dataframes for train_df and test_df for the three classes.
    
    """
    
    def __init__(self, dataset_name : str, get_prepipelined_data : bool = False, create_events : bool = False):
        self.create_events = create_events
        self.dataset_name = ''.join(c for c in unicodedata.normalize('NFKD', dataset_name.lower()) if not unicodedata.combining(c))
        self.path = r'C:\Users\lbreivik\OneDrive - KTH\Filer som tillhör John Leander - Liv Breivik\Datasets'
        self.data_path = os.path.join(self.path,self.dataset_name,'input')
        self.output_path = os.path.join(self.path,self.dataset_name,'output')
        self.pre_pipelined_path = os.path.join(self.path,'pre_pipelined_data')

        os.makedirs(self.output_path, exist_ok=True)  # creates the folder if it doesn't exist
        os.makedirs(self.pre_pipelined_path, exist_ok=True)  # creates the folder if it doesn't exist

        
        self.get_coords()
        
        #Should have an if-statement here, so that they can directly get data from pre-pipelined path
        if get_prepipelined_data == True:
            
            self.get_prepipelined()
            
        else:
        
            self.read_data()

            self.pre_pipeline_adapter()

            #self.test_train_split()
            
            
    def get_prepipelined(self):
    
        self.train_dfs = os.listdir(os.path.join(self.pre_pipelined_path, 'training'))
        self.test_dfs = os.listdir(os.path.join(self.pre_pipelined_path, 'testing'))

        self.train_dfs = [f for f in self.train_dfs if f.lower().endswith(self.dataset_name+'.csv')]    
        self.test_dfs = [f for f in self.test_dfs if f.lower().endswith(self.dataset_name+'.csv')]
    
        self.train_dfs = [pd.read_csv(os.path.join(self.pre_pipelined_path, 'training', f), index_col = False, parse_dates = ['ts']) for f in self.train_dfs]
        self.test_dfs = [pd.read_csv(os.path.join(self.pre_pipelined_path, 'testing', f), index_col = False, parse_dates = ['ts']) for f in self.test_dfs]
        
        

        return self
        
        
    def acc_iqr(self, df, k=3):
        temps = df.copy()
        cols = temps.columns[temps.columns.str.startswith('Acc')]
        q1 = temps[cols].quantile(0.2)
        q3 = temps[cols].quantile(0.8)
        iqr = q3 - q1
        upper = q3 + k*iqr
        lower = q1 - k *iqr
        bool_event = ((temps[cols]<=lower)| (temps[cols]>=upper)).any(axis = 1)
        one_min = int((pd.Timedelta('6s') / pd.Timedelta('5ms')))
        bool_event = bool_event.astype(int).rolling(one_min+1, center = True, min_periods = 1).max().astype(int).astype(bool)
        df_event = df[bool_event]
        df = df[~bool_event]
        return df, df_event
    
    def iqr_ink(self, df, k  = 3):
        df = df.copy()
        col = df.columns[df.columns.str.startswith('Ink')][0]
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        upper = q3 + k*iqr
        lower = q1 - k *iqr
        bool_event = (df[col]<=lower) | (df[col]>=upper)
        #padding    
        one_min = int((pd.Timedelta('66s') / pd.Timedelta('5ms')))
        bool_event = bool_event.astype(int).rolling(one_min+1, center = True, min_periods = 1).max().astype(int).astype(bool)
        df_event = df[bool_event]
        df = df[~bool_event]
        return df, df_event   

        
    # 1. read data
    def read_data(self):
        """
        Function for reading in data, before applying the pre-pipeline adapters.
        ----------------------------
        Input: 
        - dataset: dataset name (string)
        
        Output: 
        - "twente" will give a concatenated df
        - "toronto" will give a list of dataframes
        - "vanersborg" will give
        """
        
        match self.dataset_name:
            
            case 'twente':
                self.files = os.listdir(self.data_path)
                filepaths = [os.path.join(self.data_path,f) for f in self.files]
                self.dfs = [pd.read_csv(file) for file in filepaths]
                self.dfs = pd.concat(self.dfs)
                return self
            
            case 'toronto':
                self.files = os.listdir(self.data_path)
                filepaths = [os.path.join(self.data_path,f) for f in self.files]
                self.dfs = [pd.read_csv(filepath, encoding = 'latin-1') for filepath in filepaths]
                return self
            
            case 'vanersborg':
                if self.create_events:
                    self.files = os.listdir(self.data_path)
                    self.dfs = []

                    for i,f in tqdm.tqdm(enumerate(self.files)):
                        try:
                            file_path = os.path.join(self.data_path, f)
                            #Reading t0 from one line
                            with open(file_path) as fh:
                                line = next(islice(fh, 12, None))
                            t0 = pd.to_datetime((line.split('\t')[0].split('=')[1].strip()), format = "%m/%d/%Y %I:%M:%S %p", errors = 'coerce')
                            
                            #Reading df
                            df = pd.read_csv(
                            file_path,
                            encoding='ISO-8859-1',
                            sep='\t',  # Tab separator
                            skiprows=(list(range(0,7)) + list(range(9,36))),  # Skip metadata rows except for column
                            header = 0,
                            on_bad_lines='skip',  # Skip rows with unexpected column counts
                            skipinitialspace=True,  # Skip leading spaces after the separator
                            usecols=range(31),  # Ensure you only take the first 31 columns for full range
                            dtype = float,
                            low_memory = False
                            )
                            
                            print(t0)
                            
                            #Adding datetime stamp
                            df['ts'] = t0 + pd.to_timedelta(df['Time  1 - default sample rate'], unit = 's')
                            #Removing unnecessary columns
                            keep_cols = df.columns[(df.columns.str.startswith('Acc') )| (df.columns.str.startswith('Ink')) | (df.columns.str.startswith('ts')) | (df.columns.str.contains('AirTemp'))]
                            #df = df[keep_cols]
                            
                            #Need to fix a way of event detection
                            #df_nobridges, df_bridges = self.iqr_ink(df, k = 6)
                            #df_clean, df_trains = self.acc_iqr(df_nobridges, k = 3)
                            #Creating a list of dfs
                            #self.dfs.append(df_clean)
                            self.dfs.append(df)
                            #Writing to output paths
                            #df_clean.to_csv(os.path.join(self.output_path, 'clean_data', f), index = False)
                            #df_bridges.to_csv(os.path.join(self.output_path, 'bridge_openings', f), index = False)
                            #df_trains.to_csv(os.path.join(self.output_path, 'train_passages', f), index = False)
                            
                        except Exception as e:
                            print(f"Error in file {f}: {e}")   
                    
                    self.dfs = pd.concat(self.dfs)

                    return self
                else:
                    self.files = os.listdir(os.path.join(self.output_path, 'clean_data'))
                    filepaths = [os.path.join(self.output_path, 'clean_data', f) for f in self.files]
                    self.dfs = [pd.read_csv(file) for file in filepaths]
                    self.dfs = pd.concat(self.dfs)
                    return self
                
            case _: 
                return "Doesn't match any current dataset."

    def mixed_datetime(self,x):
        try:
            return pd.to_datetime(x, format="%Y/%m/%d %H:%M:%S")
        except ValueError:
            return pd.to_datetime(x, format="%m/%d/%Y %I:%M:%S %p")
            
            
    #2 pre_pipeline_adapter
    def pre_pipeline_adapter(self):
        """
        Pre-pipeline adapter to make all datasets available for pre-processing.
        Changes names, and splits up values so that they are all unitary datasets.
        ------------------
        Input:
        - raw_df: dataframe from read_data function
        - str_name: dataset name (string)
        Output:
        """
        #Cleaning string
        
        match self.dataset_name:
            case 'twente':
                #Keeping relevant columns and renaming them
                self.dfs = self.dfs.loc[:, self.dfs.columns.str.startswith(('VarName1','AirTemp','Inc'))]
                self.dfs = self.dfs.rename(columns = {'VarName1' : 'ts', 'AirTemp' : 'temperature'})
                self.dfs = self.dfs.rename(columns = lambda x: x if x in ['ts', 'temperature'] else f'{x}_{self.dataset_name}')
                self.dfs = [self.dfs[['ts', 'temperature', col]] for col in self.dfs.columns if col.startswith('Inc')]
                self.dfs = [df.assign(ts = pd.to_datetime(df['ts'], format='%d-%b-%Y %H:%M:%S')) for df in self.dfs]
                
            case 'toronto':
                
                #Changing column names
                self.dfs = [(df.rename(columns = {df.columns[0]: 'ts', df.columns[-1] : 'temperature'})) for df in self.dfs]
                self.dfs = [df.rename(columns = lambda x: x if x in ['ts', 'temperature'] else f'{x}_{self.dataset_name}') for df in self.dfs]
                #Making separate dfs and rearranging in order to prevent concatendated lists
                self.dfs = ([[df[['ts','temperature',col]] for col in df.drop(columns = ['ts','temperature']).columns] for df in self.dfs])
                self.dfs = list(chain.from_iterable(self.dfs))
                #Change to datetime for the ts
                self.dfs = [df.assign(ts = self.mixed_datetime(df['ts'])).sort_values('ts') for df in self.dfs]
                
            case 'vanersborg':
                
                self.dfs = self.dfs.rename(columns = {'VAISALA_Weather_Transmitter_AirTemp CH=35' : 'temperature'})
                self.dfs = self.dfs.rename(columns = lambda x: x if x in ['ts', 'temperature'] else f'{x}_{self.dataset_name}')
                self.dfs = [self.dfs[['ts', 'temperature', col]] for col in self.dfs.columns if col.startswith('Acc') or col.startswith('Ink')]
                self.dfs = [df.assign(ts = pd.to_datetime(df['ts'],format='%Y-%m-%d %H:%M:%S.%f')) for df in self.dfs]                
                
            case _: 
                return "Doesn't match any current dataset."
            
            
        return self
    
    def test_train_split(self, train_percentage = 0.7):
        #Finding a split date between 
        train_dir = os.path.join(self.pre_pipelined_path, 'training')
        test_dir  = os.path.join(self.pre_pipelined_path, 'testing')
        
        # create directories if missing
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)

        
        self.train_dfs = []
        self.test_dfs = []
        for df in self.dfs:
            split_date = pd.to_datetime((df['ts'].min()+train_percentage*(df['ts'].max()-df['ts'].min())).date())
            train_df = df.loc[df['ts']<split_date]
            test_df = df.loc[df['ts']>=split_date]
            
            train_df.to_csv(os.path.join(self.pre_pipelined_path,'training', fr'{train_df.columns[-1]}.csv'), index = False)
            test_df.to_csv(os.path.join(self.pre_pipelined_path,'testing', fr'{train_df.columns[-1]}.csv'), index = False)
            
            
            self.train_dfs.append(train_df)
            self.test_dfs.append(test_df)
            

        return self
    
    def get_coords(self):
        
        match self.dataset_name:
            case "twente":
                self.lat = 52.244554
                self.long = 6.854589
                
            case "toronto":
                self.lat = 43.650746
                self.long = -79.348575
                
            case "vanersborg":
                self.lat = 58.378725650001364
                self.long = 12.308380188441173