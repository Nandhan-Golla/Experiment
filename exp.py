from sklearn.feature_extraction.text import CountVectorizer
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
#import qiskit_aer as aer 
from qiskit_aer import AerSimulator
import pandas as pd
import numpy as np


db_list = []#pd.DataFrame()
feature_names =[]
def tokensier(txt:list):
    #sec = len(txt)//4
    sec = len(txt)
    #tokens = list(map([x] for x in sec))
    vec = CountVectorizer()
    mat = vec.fit_transform(txt)
    #db_list.append(mat)
    feature_names.append(vec.get_feature_names_out())
    db_list.extend(mat.toarray())




    #sec = len(txt) // 
doc = [  
    "I have an apple and a banana.",
    "This is a basket with an apple and an orange.",
    "The basket contains a banana and a pear."]
tokensier(doc)
feature_map = ZZFeatureMap(feature_dimension=len(db_list[0]), entanglement='full', reps=2)
df = pd.DataFrame(db_list, columns=feature_names)
print(df)
print(db_list, len(db_list))

qc = QuantumCircuit(len(db_list), len(db_list[0]))
print(qc.draw('text'))

sc_data = db_list[0]*np.pi*2
mapp = feature_map.assign_parameters(sc_data)
print(mapp.draw(output='mpl', filename='circuit'))
