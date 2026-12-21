import pandas as pd 
import numpy as np

from sklearn.model_selection import train_test_split

from omegaconf import OmegaConf
cfg = OmegaConf.load('config.yaml')

class Dataset:

    def load(filepath, sep=','):
        return pd.read_csv(filepath, sep=sep)

    def train_val_split(df_train, target):
        train_data, val_data = train_test_split(
            df_train, 
            train_size=cfg.data.train_size, 
            random_state=42,
            stratify=df_train[target]
            )

        X_train, y_train, X_val, y_val = (
            train_data.drop(columns=target),
            train_data[target],
            val_data.drop(columns=target),
            val_data[target]
        )
        return X_train, y_train, X_val, y_val

    @staticmethod
    def reduce_mem_usage(df, float16_as32=True):
        """Reduce memore usage."""

        start_mem = df.memory_usage().sum() / 1024**2
        print('Memory usage of dataframe is {:.2f} MB'.format(start_mem))

        for col in df.columns:
            col_type = df[col].dtype

            if col_type != object and str(col_type)!='category':
                c_min,c_max = df[col].min(),df[col].max()

                if str(col_type)[:3] == 'int':
                    if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                        df[col] = df[col].astype(np.int8)
                    elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                        df[col] = df[col].astype(np.int16)
                    elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                        df[col] = df[col].astype(np.int32)
                    elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                        df[col] = df[col].astype(np.int64)  
                else:
                    if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                        if float16_as32:
                            df[col] = df[col].astype(np.float32)
                        else:
                            df[col] = df[col].astype(np.float16)  
                    elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                        df[col] = df[col].astype(np.float32)
                    else:
                        df[col] = df[col].astype(np.float64)

        end_mem = df.memory_usage().sum() / 1024**2
        print('Memory usage after optimization is: {:.2f} MB'.format(end_mem))
        print('Decreased by {:.1f}%'.format(100 * (start_mem - end_mem) / start_mem))

        return df
    
