from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from scipy.stats.mstats import winsorize
from imblearn.over_sampling import SMOTE

def processing(df):
    
    df.drop_duplicates()
    
    for i in df.select_dtypes(exclude='str'):
        df[i]=winsorize(df[i],[0.05,0.05])
    
    X = df.drop(columns=['Risk_Category']) # type: ignore
    y= df['Risk_Category']
    
    category = X.select_dtypes(include='str').columns
    numerical = X.select_dtypes(exclude='str').columns
    
    X_train,X_test,y_train,y_test = train_test_split(X,y,
                                                     test_size=0.3,
                                                     random_state=1)
    
    num_pipeline = Pipeline(steps=[
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler',MinMaxScaler())
    ])
    
    cate_pipeline = Pipeline(steps=[
        ('imputer',SimpleImputer(strategy='most_frequent')),
        ('encoder',OneHotEncoder(handle_unknown='ignore',drop='first'))
    ])
    
    transformer = ColumnTransformer([
        ('num',num_pipeline,numerical),
        ('cat',cate_pipeline,category)
    ]
    )
    
    X_train = transformer.fit_transform(X_train)
    X_test = transformer.transform(X_test)
    
    sm = SMOTE()
    X_train,y_train = sm.fit_resample(X_train,y_train)  # type: ignore
    
    pca=PCA(n_components=0.95)
    X_train=pca.fit_transform(X_train) # type: ignore
    X_test=pca.transform(X_test)
    
    return X_train,X_test,y_train,y_test