import pandas as pd

def import_data(path):
    """
    Args = Path
    Returns a DataFrame
    """
    df = pd.read_csv(path)
    return df