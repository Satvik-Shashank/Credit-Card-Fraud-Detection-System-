import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def load_and_clean(filepath):
    print("loading dataset...")
    df = pd.read_csv(filepath)
    print("shape:", df.shape)
    print("fraud cases:", df['Class'].sum(), "out of", len(df))

    # remove duplicate rows if any
    before = len(df)
    df = df.drop_duplicates()
    print(f"removed {before - len(df)} duplicate rows")

    return df


def scale_features(df):
    # V1-V28 are already PCA scaled so we only need to scale Amount and Time
    scaler = StandardScaler()

    df = df.copy()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df['Time'] = scaler.fit_transform(df[['Time']])

    print("scaled Amount and Time columns")
    return df


def split_data(df):
    X = df.drop('Class', axis=1)
    y = df['Class']

    # stratify makes sure both train and test have same fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"train size: {len(X_train)}, test size: {len(X_test)}")
    print(f"fraud in train: {y_train.sum()}, fraud in test: {y_test.sum()}")

    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train):
    # SMOTE creates synthetic fraud samples so the model doesnt ignore fraud
    print("applying SMOTE to balance training data...")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)

    print(f"after SMOTE - fraud: {y_res.sum()}, legit: {(y_res == 0).sum()}")
    return X_res, y_res
