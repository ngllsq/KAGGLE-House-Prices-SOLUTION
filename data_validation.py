import pandas as pd
import numpy as np

def check_dataframe(df, name='DataFrame'):
    print(f'\n===== {name} =====')

    print(f'Shape: {df.shape}')

    print('\nMissing values:')
    print(df.isna().sum()[df.isna().sum() > 0])

    numeric = df.select_dtypes(include=np.number)

    print('\nInfinite values:')
    print(np.isinf(numeric).sum()[np.isinf(numeric).sum() > 0])

    print('\nConstant columns:')
    print(df.columns[df.nunique() <= 1].tolist())

    print('\nData types:')
    print(df.dtypes)

    print('\nDuplicate rows:')
    print(df.duplicated().sum())