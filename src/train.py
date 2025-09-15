import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier

from scipy.io import arff
import pickle
import os

# Ensure we're in the correct directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)

# Load ARFF file
data_path = os.path.join(project_dir, 'data', 'dataset.arff')
data, meta = arff.loadarff(data_path)

# Convert to Pandas DataFrame
df = pd.DataFrame(data)

# Decode all byte-string columns into strings
for column in df.columns:
    if df[column].dtype == 'object':  # Byte strings are usually stored as 'object' dtype
        try:
            df[column] = df[column].str.decode('utf-8')  # Decode to regular strings
        except AttributeError:
            pass  # Column doesn't contain byte strings

# Normalize column names
df.columns = df.columns.str.lower().str.replace(' ', '_')

# Change the result as type int
df['result'] = df['result'].astype(int)

# Split data into train and test sets
df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=11)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=11)

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)
df_full_train = df_full_train.reset_index(drop=True)

# Extract target variables
y_train = df_train.result.values
y_val = df_val.result.values
y_test = df_test.result.values
y_full_train = df_full_train.result.values

# Remove target from feature sets
del df_train['result']
del df_val['result']
del df_test['result']

# Identify categorical and numerical features
categorical = list(df_train.dtypes[df.dtypes == 'object'].index)
numerical = list(df_train.dtypes[df.dtypes != 'object'].index)

# Create train dict for one-hot encoding
train_dict = df_train[categorical + numerical].to_dict(orient='records')

# Create and train the model
dv = DictVectorizer(sparse=False)
X_train = dv.fit_transform(train_dict)
rf = RandomForestClassifier(n_estimators=25,
                           max_depth=15,
                           random_state=1)

rf.fit(X_train, y_train)

# Save the model
model_path = os.path.join(project_dir, 'models', 'phishing_model.bin')
with open(model_path, 'wb') as f_out:
    pickle.dump((dv, rf), f_out, protocol=4)

print(f"Model trained and saved to {model_path}")

def train_and_save_model():
    """Train the model and save it to a file. Used by other modules."""
    # Ensure we're in the correct directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    # Load ARFF file
    data_path = os.path.join(project_dir, 'data', 'dataset.arff')
    data, meta = arff.loadarff(data_path)
    
    # Convert to Pandas DataFrame
    df = pd.DataFrame(data)
    
    # Decode all byte-string columns into strings
    for column in df.columns:
        if df[column].dtype == 'object':  # Byte strings are usually stored as 'object' dtype
            try:
                df[column] = df[column].str.decode('utf-8')  # Decode to regular strings
            except AttributeError:
                pass  # Column doesn't contain byte strings
    
    # Normalize column names
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    
    # Change the result as type int
    df['result'] = df['result'].astype(int)
    
    # Split data into train and test sets
    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=11)
    
    # Extract target variables
    y_full_train = df_full_train.result.values
    
    # Remove target from feature sets
    del df_full_train['result']
    
    # Create train dict for one-hot encoding
    train_dict = df_full_train.to_dict(orient='records')
    
    # Create and train the model
    dv = DictVectorizer(sparse=False)
    X_train = dv.fit_transform(train_dict)
    rf = RandomForestClassifier(n_estimators=25,
                               max_depth=15,
                               random_state=1)
    
    rf.fit(X_train, y_full_train)
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.join(project_dir, 'models'), exist_ok=True)
    
    # Save the model
    model_path = os.path.join(project_dir, 'models', 'phishing_model.bin')
    with open(model_path, 'wb') as f_out:
        pickle.dump((dv, rf), f_out, protocol=4)
    
    return model_path

