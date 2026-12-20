"""Verifica artefactos propios del proyecto de referencia sin modificar los datos."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, confusion_matrix
from pypdf import PdfReader

BASE = Path(__file__).resolve().parent
RES = BASE / 'resultados'
modelos = joblib.load(RES/'modelos.joblib')
df = pd.read_csv(RES/'prueba.csv')
met = pd.read_csv(RES/'metricas.csv',index_col=0)
ranking = pd.read_csv(RES/'priorizacion.csv',index_col=0)
assert (len(df),df.inactivo.sum())==(2500,995)
assert modelos['elegido']=='Red MLP' and len(modelos['modelos'])==3
perfiles = pd.DataFrame([[118,1,145.,8,0,0,0],[9,8,2480.,58,146,1,2]],columns=modelos['variables'])
for nombre,m in modelos['modelos'].items():
    probabilidades = m['estimador'].predict_proba(perfiles)[:,1]
    assert 0<=probabilidades[1]<probabilidades[0]<=1
    assert np.isclose(roc_auc_score(df.inactivo,df[nombre]),met.loc[nombre,'AUC'])
    matriz=confusion_matrix(df.inactivo,df[nombre]>=m['umbral']).ravel()
    np.testing.assert_array_equal(matriz,met.loc[nombre,['VN','FP','FN','VP']].to_numpy())
    if nombre=='Red MLP':
        np.testing.assert_allclose(probabilidades,[.743153,.089403],atol=.002)
for n in ranking.index:
    lista=np.argsort(-df[n].to_numpy(),kind='stable')[:500]
    assert df.inactivo.to_numpy()[lista].sum()==ranking.loc[n,'inactivos']
assert len(PdfReader(BASE/'recursos'/'base_poster.pdf').pages)==1
cuaderno=json.loads((BASE/'ACA1_Retencion.ipynb').read_text(encoding='utf8'))
assert not any(s['output_type']=='error' for c in cuaderno['cells'] for s in c.get('outputs',[]))
print('Comprobación correcta. Los 3 modelos, las matrices, el ranking, el PDF base y el notebook son coherentes.')
