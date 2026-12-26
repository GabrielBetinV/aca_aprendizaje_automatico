"""Simulador de retención del ACA 1. Ejecutar con python -m streamlit run app.py."""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import sklearn

ROOT = Path(__file__).resolve().parent
RES = ROOT/'resultados'
st.set_page_config(page_title="Retención a 90 días · CRM",layout="wide",initial_sidebar_state="collapsed")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width:1220px;padding:3.9rem 2.25rem 1.6rem;}
[data-testid="stHeader"] {height:2.8rem;background:#FAFBFA;}
div[data-testid="stVerticalBlock"]{gap:.72rem}
[data-testid="stTabs"] [role="tab"] p {font-size:16px;font-weight:600;}
[data-testid="stTabs"] [role="tablist"] {gap:2.2rem}
[data-testid="stNumberInput"] label p {font-size:.94rem;font-weight:600}
[data-testid="stButton"] button {border-color:#B9CFCE;background:#FFF;height:2.6rem}
.banner {background:#0C3245;color:white;padding:22px 28px;border-radius:17px;display:flex;align-items:center;justify-content:space-between;gap:12px}
.eyebrow {font-size:12px;font-weight:750;letter-spacing:2px;color:#80E4CA;}
.heading {font-weight:720;letter-spacing:-1.2px;font-size:34px;line-height:1.28;margin-top:4px}
.headside {color:#D8EBEE;font-size:15px;line-height:1.55;text-align:right}
.section {font-size:22px;font-weight:700;letter-spacing:-.55px;margin:7px 0 2px;}
.muted {font-size:14px;color:#4E6571;line-height:1.48;margin:0 0 3px}
.panel {background:#FFF;border:1px solid #DDE6E6;padding:14px 20px;border-radius:14px;margin-top:8px}
.metric {font-weight:700;font-size:26px;line-height:1.15;letter-spacing:-.6px;}
.line {display:flex;align-items:center;justify-content:space-between;gap:9px}
.label {font-weight:600;font-size:16px}
.track {height:10px;background:#E8EEEE;border-radius:6px;position:relative;margin:10px 0 7px}
.fill {height:10px;border-radius:6px}
.mark {height:18px;width:2.5px;position:absolute;top:-4px;background:#183545}
.note {background:#E2F3EE;border-radius:12px;padding:14px 19px;font-size:15px;color:#134D47;line-height:1.46;margin-top:5px}
.kpi {background:#E4F3EE;border-radius:14px;padding:15px 17px;margin:5px 0 10px;}
.kpi .metric {font-size:32px;color:#005C52;margin-top:4px;}
@media(max-width:730px){[data-testid="stMainBlockContainer"]{padding:3.6rem 1rem 1rem}.headside{display:none}.heading{font-size:27px}.banner{padding:16px}.eyebrow{font-size:10px}[data-testid="stTabs"] [role="tablist"]{gap:1rem}}
</style>""",unsafe_allow_html=True)

def html(texto):
    st.markdown(texto,unsafe_allow_html=True)

def pct(x):
    return f'{x*100:.1f} %'.replace('.',',')

def num(x):
    return f'{x:,.0f}'.replace(',','.')

def seccion(titulo,nota=''):
    html(f'<div class="section">{titulo}</div><div class="muted">{nota}</div>')

@st.cache_resource
def cargar(_ruta,version):
    # Se utiliza exclusivamente el artefacto que acompaña al proyecto.
    return joblib.load(_ruta)

ruta = RES/'modelos.joblib'
if not ruta.exists():
    st.error("Faltan los modelos. Ejecuta python entrenar.py desde la carpeta del proyecto.")
    st.stop()
paquete = cargar(ruta,ruta.stat().st_mtime_ns)
if paquete['sklearn']!=sklearn.__version__:
    st.warning("La versión de scikit-learn difiere de la del entrenamiento. Instala requirements.txt.")
modelos,campos,principal = paquete['modelos'],paquete['variables'],paquete['elegido']
prueba=pd.read_csv(RES/'prueba.csv')
met=pd.read_csv(RES/'metricas.csv',index_col=0)
nombres={'Logística':'Regresión logística','Bosque':'Bosque aleatorio','Red MLP':'Red neuronal MLP',
         'Solo recencia':'Solo recencia'}
ejemplos={'Compra única':[118,1,145.,8,0,0,0],
          'Ocasional':[48,3,680.,28,76,0,1],
          'Frecuente':[9,8,2480.,58,146,1,2]}
def preset(nombre):
    for k,v in zip(campos,ejemplos[nombre]):
        st.session_state[k]=v
if 'recencia' not in st.session_state:
    preset('Compra única')

html("""<div class="banner"><div><div class="eyebrow">CRM &nbsp; / &nbsp; ONLINE RETAIL II</div>
<div class="heading">Retención a 90 días</div></div>
<div class="headside">Historial de 180 días<br>Reino Unido · Compras en GBP</div></div>""")
sim,camp,comp,poster=st.tabs(['Simulador','Campaña','Modelos','Póster'])
with sim:
    izq,der=st.columns([1.08,1],gap='large')
    with izq:
        seccion('Historial del cliente','Elige un perfil de ejemplo o edita los valores para comparar los tres modelos.')
        for col,perfil in zip(st.columns(3),ejemplos):
            col.button(perfil,on_click=preset,args=(perfil,),width='stretch')
        a,b=st.columns(2)
        with a:
            r=st.number_input('Días sin comprar',1,180,key='recencia')
            g=st.number_input('Gasto bruto (£)',0.01,999999.99,step=10.,key='gasto')
            d=st.number_input('Días entre primera y última compra',0,179,key='amplitud',
                help='Diferencia en días dentro del periodo de 180 días. Una sola factura implica cero.')
            fno=st.number_input('Facturas en días no laborales',0,500,key='no_laborales',
                help='Facturas de sábado, domingo o festivo de Inglaterra.')
        with b:
            f=st.number_input('Facturas de compra',1,500,key='frecuencia')
            p=st.number_input('Productos distintos',1,5000,key='productos')
            c=st.number_input('Cancelaciones',0,500,key='cancelaciones',
                help='Documentos C distintos en los últimos 180 días.')
            html(f'<div class="note">Promedio por factura<br><b>£ {g/f:,.2f}</b></div>')
    with der:
        seccion('Riesgo de inactividad','La marca vertical indica el umbral de alerta de cada modelo.')
        problemas=[]
        if r+d>180: problemas.append('La suma de días sin compra y días entre compras no puede superar 180.')
        if f==1 and d: problemas.append('Con una sola factura, el intervalo entre compras debe ser cero.')
        if fno>f: problemas.append('Las facturas en días no laborales superan el total de compras.')
        if d==0 and fno not in (0,f): problemas.append('Si todas las compras fueron el mismo día, todas o ninguna son de día no laboral.')
        if problemas:
            for alerta in problemas: st.warning(alerta)
        else:
            X=pd.DataFrame([{k:st.session_state[k] for k in campos}])
            for nombre in [principal]+[k for k in modelos if k!=principal]:
                m=modelos[nombre]
                prob=m['estimador'].predict_proba(X)[0,1]
                u=m['umbral']
                color='#B65A21' if prob>=u else '#007666'
                nivel='Alerta' if prob>=u else 'Sin alerta'
                html(f"""<div class="panel"><div class="line"><div class="label">{nombres[nombre]}</div>
                <span class="metric" style="color:{color}">{pct(prob)}</span></div>
                <div class="track"><div class="fill" style="width:{100*prob}%;background:{color}"></div>
                <div class="mark" style="left:{100*u}%"></div></div>
                <div class="line muted"><b style="color:{color}">{nivel}</b><span>Umbral {u:.0%}</span></div></div>""")
            html('<div class="note"><b>Cómo leer el resultado</b><br>El puntaje estima 90 días sin compras. Úsalo para ordenar perfiles. La red sobreestimó el riesgo medio en la prueba.</div>')
            if any(v>lim for v,lim in zip([f,g,p,c,fno],[99,166763.39,1062,21,21])) or g<1.3:
                st.warning("Perfil fuera del rango de entrenamiento. Interpreta el resultado con cautela.")
with camp:
    seccion('¿A cuántos clientes contactar?','Simulación retrospectiva sobre 2.500 compradores del 1 de septiembre de 2011.')
    a,b=st.columns([1,1.5],gap='large')
    orden_modelos=[principal]+[n for n in modelos if n!=principal]+['Solo recencia']
    with a: politica=st.selectbox('Regla de prioridad',orden_modelos,format_func=nombres.get)
    with b: cupo=st.slider('Porcentaje de la cartera',5,100,20,5,format='%d %%')
    y=prueba.inactivo.to_numpy()
    k=int(np.ceil(len(y)*cupo/100))
    casos={n:int(y[np.argsort(-prueba[n].to_numpy(),kind='stable')[:k]].sum()) for n in orden_modelos}
    total=casos[politica]
    for col,(tit,valor) in zip(st.columns(4),[('Contactos disponibles',num(k)),('Inactivos en la lista',num(total)),
                       ('Precisión de la lista',pct(total/k)),('Frente al azar',f'{total/k/y.mean():.2f} ×'.replace('.',','))]):
        with col: html(f'<div class="kpi"><div class="muted">{tit}</div><div class="metric">{valor}</div></div>')
    a,b=st.columns([1.25,1],gap='large')
    with a:
        seccion('Inactivos entre los seleccionados',f'Cada barra representa una lista de {num(k)} contactos.')
        for n,v in list(casos.items())+[('Azar',k*y.mean())]:
            color='#007767' if n==politica else ('#AAB9BB' if n=='Azar' else '#476681')
            html(f"""<div class="line"><span>{nombres.get(n,'Azar (esperado)')}</span><b>{num(v) if v==round(v) else f'{v:.1f}'.replace('.',',')}</b></div>
            <div class="track" style="margin:4px 0 1px"><div class="fill" style="width:{100*v/k}%;background:{color}"></div></div>""")
    with b:
        seccion('Lectura de la campaña')
        html(f"""<div class="note">La lista cubre el <b>{pct(total/y.sum())}</b> de los {num(y.sum())} clientes que pasaron 90 días sin comprar. Otros <b>{num(k-total)}</b> seleccionados sí regresaron.</div>""")
        st.write('El modelo ordena el riesgo. Para saber si un mensaje genera una compra adicional hace falta comparar grupos aleatorios con y sin contacto.')
        st.caption('Los empates conservan el orden de la base. La referencia aleatoria equivale al cupo multiplicado por la tasa de inactividad.')
with comp:
    seccion('Desempeño fuera de muestra','Se eligieron los parámetros y umbrales en junio de 2011. La prueba cubre septiembre a noviembre de 2011.')
    tabla=met[['AUC','AP','umbral','precision','sensibilidad','F1','Brier']].copy()
    tabla.columns=['AUC ROC','AP','Umbral','Precisión','Sensibilidad','F1','Brier']
    tabla.index=[nombres[n] for n in tabla.index]
    st.dataframe(tabla.style.format('{:.3f}',decimal=','),width='stretch')
    html('<div class="note"><b>¿Cuál elegir?</b> La red MLP lideró la AUC de validación. El bosque detectó más inactivos al aplicar su umbral. Los intervalos de las diferencias de AUC incluyen cero.</div>')
    a,b=st.columns(2,gap='large')
    with a:
        sel=st.selectbox('Matriz de confusión',orden_modelos[:-1],format_func=nombres.get)
        v=met.loc[sel]
        st.table(pd.DataFrame([[int(v.VN),int(v.FP)],[int(v.FN),int(v.VP)]],
            index=['Regresó','Inactivo'],columns=['Sin alerta','Alerta']))
    with b:
        seccion('Qué miden las cifras')
        st.write('AUC evalúa el orden del riesgo. AP resume la precisión a distintos niveles de sensibilidad. F1 combina precisión y sensibilidad. Un Brier menor indica menor error de probabilidad.')
        st.download_button('Descargar métricas CSV',(RES/'metricas.csv').read_bytes(),'metricas.csv','text/csv')
with poster:
    seccion('Generar el póster con enlaces públicos','Ingresa los vínculos publicados y verifica su acceso en una ventana privada. No se publicará ningún archivo desde esta aplicación.')
    with st.form('datos_poster'):
        autor=st.text_input('Integrantes',value='Gabril Antonio Betin Valdes · Jenny Carolina Pedraza López · Kevin David Acero Rodríguez · John Alexander Mendoza Sanabria · Santiago Loaiza Sánchez',max_chars=155)
        url_repo=st.text_input('Repositorio público con el notebook y el código',placeholder='https://github.com/…')
        url_app=st.text_input('Aplicación pública',placeholder='https://…streamlit.app')
        url_video=st.text_input('Video público de YouTube',placeholder='https://youtu.be/…')
        generar=st.form_submit_button('Preparar PDF',type='primary')
    if generar:
        from personalizar import crear_pdf
        try:
            pdf=crear_pdf(autor,[url_repo,url_app,url_video])
            st.download_button('Descargar póster con enlaces y códigos QR',pdf,'Poster_ACA1_Final.pdf','application/pdf')
        except ValueError as error:
            st.error(str(error))
st.divider()
st.caption('CUN · Aprendizaje Automático · ACA 1   /   Datos de Chen, Online Retail II (UCI, CC BY 4.0) · Ejercicio académico con datos históricos.')
