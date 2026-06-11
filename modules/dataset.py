import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_df(csv_path, text_col="text", label_col="moderate", train_size=100):
    df = pd.read_csv(csv_path)
    df[text_col] = df[text_col].astype(str).str.replace("\n", " ").str.strip()
    df = df[df[text_col] != ""].drop_duplicates(text_col).head(train_size).reset_index(drop=True)
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[label_col])
    return df_train, df_test
