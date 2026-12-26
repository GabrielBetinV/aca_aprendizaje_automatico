"""Reconstruye los datos, el modelo y las métricas. Ejecutar desde la carpeta del proyecto."""
# %% entorno
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen
from hashlib import sha256
import json
import numpy as np
import pandas as pd
import holidays
import joblib
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, accuracy_score, balanced_accuracy_score,
    f1_score, confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

BASE = Path.cwd()
DATOS, SALIDA = BASE / 'datos', BASE / 'resultados'
for carpeta in (DATOS, SALIDA):
    carpeta.mkdir(exist_ok=True)
SEMILLA = 42
print('pandas', pd.__version__, '· scikit-learn', sklearn.__version__)
# %% leer
URL = 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip'
HUELLA = 'bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980'
HOJAS = ['Year 2009-2010', 'Year 2010-2011']

def leer_periodos():
    rutas = [DATOS / f'periodo_{i}.parquet' for i in (1, 2)]
    if not all(r.is_file() for r in rutas):
        origen = DATOS / 'online_retail_II.xlsx'
        if not origen.exists():
            with urlopen(URL, timeout=180) as respuesta:
                with ZipFile(BytesIO(respuesta.read())) as z:
                    origen.write_bytes(z.read(origen.name))
        if sha256(origen.read_bytes()).hexdigest() != HUELLA:
            raise ValueError('El Excel difiere del original analizado. Revise la versión de UCI.')
        tablas = pd.read_excel(origen, sheet_name=HOJAS, engine='calamine',
            dtype={'Invoice':str, 'StockCode':str, 'Customer ID':'Int64', 'Description':'string'},
            keep_default_na=False, na_values=[''])
        for hoja, ruta in zip(HOJAS, rutas):
            tablas[hoja].to_parquet(ruta, compression='zstd', index=False)
    return [pd.read_parquet(r) for r in rutas]

a, b = leer_periodos()
assert list(a) == list(b) and len(a) + len(b) == 1_067_371
auditoria = pd.DataFrame([dict(hoja=nombre, lineas=len(t), facturas=t.Invoice.nunique(),
    clientes=t['Customer ID'].nunique(), sin_id=t['Customer ID'].isna().sum(),
    sin_descripcion=t.Description.isna().sum(), repetidas=t.duplicated().sum(),
    inicio=t.InvoiceDate.min().date(), fin=t.InvoiceDate.max().date())
    for nombre,t in zip(HOJAS,[a,b])]).set_index('hoja')
print(auditoria.to_string())
# %% integrar
def integrar(a,b):
    inicio, fin = b.InvoiceDate.min(), a.InvoiceDate.max()
    izq, der = a[a.InvoiceDate >= inicio], b[b.InvoiceDate <= fin]
    # Compara el contenido de las ocho columnas sin depender del orden de las filas.
    def conteo(t):
        return pd.util.hash_pandas_object(t, index=False).value_counts().sort_index()
    assert conteo(izq).equals(conteo(der)), 'El solapamiento cambió. Revisar antes de consolidar.'
    union = pd.concat([a[a.InvoiceDate < inicio], b], ignore_index=True)
    return union, len(izq)
bruto, solape = integrar(a,b)
print(f'Líneas compartidas: {solape:,} | Consolidadas: {len(bruto):,}')
print('Nulos después de integrar\n', bruto.isna().sum().to_string())
# %% depurar
def depurar(t):
    pasos = []
    def elegir(nombre, tabla, mascara):
        salida = tabla.loc[mascara].copy()
        pasos.append((nombre, len(tabla)-len(salida), len(salida)))
        return salida
    t = elegir('Cliente identificado',t,t['Customer ID'].notna())
    t = elegir('Mercado del Reino Unido',t,t.Country.eq('United Kingdom'))
    t = elegir('Líneas distintas',t,~t.duplicated())
    t = elegir('Código de mercancía',t,t.StockCode.str.fullmatch(r'[0-9]{5}[A-Za-z]*',na=False))
    t = elegir('Precio positivo',t,t.Price.gt(0))
    es_abono = t.Invoice.str.upper().str.startswith('C')
    t = elegir('Signo y documento válidos', t,
        (~es_abono & t.Quantity.gt(0)) | (es_abono & t.Quantity.lt(0)))
    t['id'] = t['Customer ID'].astype('int64')
    t['fecha'] = t.InvoiceDate.dt.normalize()
    t['gbp'] = (t.Price * t.Quantity).round(2)
    t['abono'] = t.Invoice.str.upper().str.startswith('C')
    columnas = ['id','fecha','Invoice','StockCode','gbp','abono']
    return t[columnas], pd.DataFrame(pasos,columns=['regla','excluidas','quedan'])

mov, control = depurar(bruto)
print(control.to_string(index=False))
print(mov.groupby('abono').agg(lineas=('id','size'),documentos=('Invoice','nunique'),
                                 clientes=('id','nunique')))
assert not mov.isna().any().any()
del a,b,bruto
# %% calendario
def crear_calendario():
    festivos = holidays.country_holidays('GB', subdiv='ENG', years=range(2009,2012))
    cal = pd.DataFrame({'fecha': pd.date_range('2009-12-01','2011-12-09')})
    cal['festivo'] = cal.fecha.dt.date.isin(set(festivos.keys()))
    cal['no_laboral'] = cal.festivo | cal.fecha.dt.dayofweek.ge(5)
    assert cal.loc[cal.fecha.eq('2011-04-29'),'festivo'].item()
    return cal

calendario = crear_calendario()
ventas = mov[~mov.abono].merge(calendario,on='fecha',how='left',validate='m:1')
abonos = mov[mov.abono].copy()
assert len(ventas)+len(abonos) == len(mov) and ventas.no_laboral.notna().all()
# El grano del documento es cliente + factura. Su fecha es la del primer movimiento.
facturas = (ventas.groupby(['id','Invoice'],as_index=False)
            .agg(fecha=('fecha','min'),importe=('gbp','sum'),no_laboral=('no_laboral','first')))
assert ventas.groupby(['id','Invoice']).fecha.nunique().max() == 1
print(f'{len(calendario)} días, {len(facturas):,} facturas, {facturas.id.nunique():,} compradores.')
print('Facturas de fin de semana o festivo:', int(facturas.no_laboral.sum()))
# %% panel
VARIABLES = ['recencia','frecuencia','gasto','productos','amplitud','cancelaciones','no_laborales']
CORTES = pd.to_datetime(['2010-06-01','2010-09-01','2010-12-01','2011-03-01',
                         '2011-06-01','2011-09-01'])
HISTORIA, HORIZONTE = pd.Timedelta(days=180), pd.Timedelta(days=90)

def foto(corte):
    inicio, fin = corte-HISTORIA, corte+HORIZONTE
    assert inicio >= mov.fecha.min() and fin <= mov.fecha.max()
    def historia(t):
        return t.loc[t.fecha.ge(inicio) & t.fecha.lt(corte)]
    f = historia(facturas)
    base = f.groupby('id').agg(primera=('fecha','min'), ultima=('fecha','max'),
        frecuencia=('Invoice','size'), gasto=('importe','sum'),
        no_laborales=('no_laboral','sum'))
    prod = historia(ventas).groupby('id').StockCode.nunique().rename('productos')
    canc = historia(abonos).groupby('id').Invoice.nunique().rename('cancelaciones')
    base = base.join(prod,validate='1:1').join(canc,how='left',validate='1:1')
    base['cancelaciones'] = base.cancelaciones.fillna(0).astype(int)
    base['recencia'] = (corte-base.ultima).dt.days
    base['amplitud'] = (base.ultima-base.primera).dt.days
    base['gasto'] = base.gasto.round(2)
    # La única lectura del horizonte futuro se utiliza para construir la etiqueta.
    vuelven = facturas.loc[facturas.fecha.ge(corte) & facturas.fecha.lt(fin),'id'].unique()
    base['inactivo'] = (~base.index.isin(vuelven)).astype(int)
    base['corte'] = corte
    return base[VARIABLES+['corte','inactivo']].reset_index()

assert all(CORTES[:-1]+HORIZONTE <= CORTES[1:])
panel = pd.concat([foto(d) for d in CORTES], ignore_index=True)
assert not panel.duplicated(['corte','id']).any() and not panel.isna().any().any()
assert (panel.recencia+panel.amplitud <= 180).all() and (panel.no_laborales<=panel.frecuencia).all()
train = panel[panel.corte < CORTES[-2]].copy()
val = panel[panel.corte == CORTES[-2]].copy()
test = panel[panel.corte == CORTES[-1]].copy()
print('Entrenamiento, validación y prueba:',len(train),len(val),len(test))
print('Clientes en entrenamiento:',train.id.nunique(),'· Usuarios de prueba vistos al entrenar:',
      test.id.isin(train.id).sum())
print(train.groupby('corte').inactivo.agg(['size','sum','mean']).round(4))
# %% explorar
print(train[VARIABLES].describe(percentiles=[.5,.9,.99]).round(2).T.to_string())
def tasas(col, limites, nombres):
    grupo = pd.cut(train[col], limites,labels=nombres,include_lowest=True)
    return train.groupby(grupo,observed=True).inactivo.agg(n='size',tasa='mean')
por_dias = tasas('recencia',[0,30,60,90,120,150,180],
                 ['1–30','31–60','61–90','91–120','121–150','151–180'])
por_frec = tasas('frecuencia',[0,1,2,3,5,10,np.inf],['1','2','3','4–5','6–10','11+'])
print(por_dias.round(3),por_frec.round(3),sep='\n')
# %% modelos
def candidatos():
    for c in (0.1, 1.0):
        yield 'Logística', f'C={c}', make_pipeline(FunctionTransformer(np.log1p),
            StandardScaler(), LogisticRegression(C=c, max_iter=1000,random_state=SEMILLA))
    for hoja in (8, 25):
        yield 'Bosque', f'hoja={hoja}', make_pipeline(RandomForestClassifier(
            n_estimators=250, min_samples_leaf=hoja, max_features='sqrt', n_jobs=1,
            random_state=SEMILLA))
    for capas in [(16,8),(32,16)]:
        yield 'Red MLP', f'capas={capas}', make_pipeline(FunctionTransformer(np.log1p),
            StandardScaler(), MLPClassifier(hidden_layer_sizes=capas, activation='relu',
            solver='adam', alpha=0.01, batch_size=128, learning_rate_init=0.002,
            max_iter=350, tol=0.0003, n_iter_no_change=15, random_state=SEMILLA))

def umbral_validado(y,p):
    # En caso de empate preferimos el más próximo a 0,5.
    rejilla = np.arange(5,96)/100
    return float(max(rejilla, key=lambda u:(balanced_accuracy_score(y,p>=u),-abs(u-.5))))

def ajustar(train,val):
    mejores, registro = {}, []
    with threadpool_limits(limits=1):
        for nombre,config,modelo in candidatos():
            modelo.fit(train[VARIABLES],train.inactivo)
            p = modelo.predict_proba(val[VARIABLES])[:,1]
            auc = roc_auc_score(val.inactivo,p)
            registro.append(dict(modelo=nombre,config=config,AUC_val=auc,
                AP_val=average_precision_score(val.inactivo,p)))
            if nombre not in mejores or mejores[nombre]['auc_val']<auc:
                mejores[nombre] = dict(estimador=modelo, config=config, auc_val=float(auc),
                    umbral=umbral_validado(val.inactivo,p))
    return mejores,pd.DataFrame(registro)

modelos, busqueda = ajustar(train,val)
elegido = max(modelos,key=lambda n:modelos[n]['auc_val'])
print(busqueda.round(5).to_string(index=False))
print('Selección previa a la prueba:',elegido)
print('Umbrales:',{n:m['umbral'] for n,m in modelos.items()})
mlp = modelos['Red MLP']['estimador'][-1]
print('Épocas de la MLP:',mlp.n_iter_, '· Pérdida final:', round(mlp.loss_,4))
# %% evaluar
y = test.inactivo.to_numpy()
probas = {n:m['estimador'].predict_proba(test[VARIABLES])[:,1] for n,m in modelos.items()}

def evaluar(y,p,u):
    clase = (p>=u).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,clase,labels=[0,1]).ravel()
    return dict(umbral=u,AUC=roc_auc_score(y,p), AP=average_precision_score(y,p),
        exactitud=accuracy_score(y,clase),precision=precision_score(y,clase,zero_division=0),
        sensibilidad=recall_score(y,clase), especificidad=tn/(tn+fp), F1=f1_score(y,clase),
        balanceada=balanced_accuracy_score(y,clase), Brier=brier_score_loss(y,p),
        VN=tn,FP=fp,FN=fn,VP=tp)

metricas = pd.DataFrame({n:evaluar(y,p,modelos[n]['umbral']) for n,p in probas.items()}).T
print(panel.groupby('corte').inactivo.agg(['size','sum','mean']).round(4))
print(metricas.T.round(4).to_string())
print('AUC de ordenar solo por días sin compra:',round(roc_auc_score(y,test.recencia),4))
print('Brier de la tasa constante de entrenamiento:',round(brier_score_loss(y,np.full(len(y),train.inactivo.mean())),4))
print('Riesgo medio pronosticado:', {n:round(p.mean(),4) for n,p in probas.items()})
# %% incertidumbre
def bootstrap_auc(y,probas,n=1000):
    rng = np.random.default_rng(SEMILLA)
    resultados = []
    for i in range(n):
        idx = rng.integers(0,len(y),len(y))
        if len(np.unique(y[idx]))==2:
            resultados.append({k:roc_auc_score(y[idx],v[idx]) for k,v in probas.items()})
    return pd.DataFrame(resultados)
replicas = bootstrap_auc(y,probas)
intervalos = replicas.quantile([.025,.975]).T
print('IC del 95 % por cliente\n',intervalos.round(4))
for n in modelos:
    if n != elegido:
        print(elegido,'menos',n, np.round(np.quantile(replicas[elegido]-replicas[n],[.025,.975]),4))
# %% campana
def campana(y,p,fraccion):
    k = int(np.ceil(len(y)*fraccion))
    orden = np.argsort(-np.asarray(p),kind='stable')[:k]
    casos = int(y[orden].sum())
    return dict(cupos=k,inactivos=casos,retornan=k-casos,precision=casos/k,
                cobertura=casos/int(y.sum()),lift=(casos/k)/y.mean(),azar=k*y.mean())
politicas = {**probas, 'Solo recencia':test.recencia.to_numpy()}
ranking = pd.DataFrame({n:campana(y,p,.20) for n,p in politicas.items()}).T
print(ranking.round(3).to_string())
importancia = permutation_importance(modelos[elegido]['estimador'],val[VARIABLES],val.inactivo,
    n_repeats=10,random_state=SEMILLA,scoring='roc_auc',n_jobs=1)
imp = pd.Series(importancia.importances_mean,index=VARIABLES).sort_values(ascending=False)
print('Pérdida media de AUC al permutar en validación\n',imp.round(4))
# %% guardar
joblib.dump({'modelos':modelos,'variables':VARIABLES,'elegido':elegido,
    'sklearn':sklearn.__version__},SALIDA/'modelos.joblib',compress=3)
metricas.to_csv(SALIDA/'metricas.csv',index_label='modelo')
busqueda.to_csv(SALIDA/'ajuste.csv',index=False)
intervalos.to_csv(SALIDA/'intervalos.csv',index_label='modelo')
ranking.to_csv(SALIDA/'priorizacion.csv',index_label='modelo')
prueba = pd.DataFrame({'inactivo':y,**probas,'Solo recencia':test.recencia.to_numpy()})
prueba.to_csv(SALIDA/'prueba.csv',index=False)
control.to_csv(SALIDA/'limpieza.csv',index=False)
auditoria.to_csv(SALIDA/'origen.csv')
panel.groupby('corte').inactivo.agg(['size','sum','mean']).to_csv(SALIDA/'cortes.csv')
# Verificación de persistencia usando solo el archivo creado localmente.
guardado = joblib.load(SALIDA/'modelos.joblib')
for nombre, m in guardado['modelos'].items():
    np.testing.assert_allclose(m['estimador'].predict_proba(test[VARIABLES])[:,1],probas[nombre])
print('Se verificaron las predicciones de los tres modelos guardados.')
