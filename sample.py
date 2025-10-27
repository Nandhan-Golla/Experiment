import pandas as pd 
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier
import joblib

data = pd.DataFrame(pd.read_csv("Data/archive/kindey stone urine analysis.csv"))
#print(data.head(10))

class SelfTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, stat:str, Data_X, Data_Y):
        self.imputer = SimpleImputer(strategy=stat)
        self.encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.X= Data_X
        self.Y = Data_Y

    def fit(self, X=None, y=None):
        return self

    def fit_transform(self, X=None):
        return self.scaler.fit_transform(self.imputer.fit_transform(self.X)), self.Y
        

data_X = data.drop(columns=['target'])
data_Y = data['target']
transformer = SelfTransformer(stat="mean", Data_X=data_X, Data_Y=data_Y)
data_X, data_Y = transformer.fit_transform(None)

data_X = pd.DataFrame(data_X)
data_Y = pd.DataFrame(data_Y)
#data_X = transformer.fit_transform(data_X, data_y)
#data_X, data_Y = transformer.fit_transform(None)

X_train, X_test, y_train, y_test = train_test_split(data_X, data_Y)
print("Model Intiliased")
model = DecisionTreeClassifier()
print("Training")
model.fit(X_train, y_train)
print("Training_ Done")
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
joblib.dump(model, "KidneyClassifer")
