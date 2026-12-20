# Guía para construir y publicar `app.py` (Streamlit + GitHub)

**ACA 1 · Retención a 90 días.** Integrantes: Gabril Antonio Betin Valdes · Jenny Carolina Pedraza López · Kevin David Acero Rodríguez · John Alexander Mendoza Sanabria

Esta guía explica cómo está construida la aplicación, cómo probarla en el computador y cómo publicarla en Streamlit Community Cloud desde GitHub. Corresponde al **paso 5** de la guía del ACA 1 y al criterio de la rúbrica *Aplicación interactiva Streamlit* (15 %).

---

## 1. Idea general: el cuaderno entrena y la app consume

```
Cuaderno (ACA1_Retencion.ipynb)                     App (app.py)
───────────────────────────────                     ────────────
EDA → limpieza → 3 modelos → evaluación             Lee resultados/ y responde al instante
            │                                                 ▲
            └──► resultados/modelos.joblib ───────────────────┤  pestaña Simulador
                 resultados/prueba.csv     ───────────────────┤  pestaña Campaña
                 resultados/metricas.csv   ───────────────────┘  pestaña Modelos
```

La app **no entrena nada**. Carga los tres modelos ya entrenados y guardados en la sección 7 del cuaderno, y usa `predict_proba` para calcular el riesgo de un cliente cada vez que el usuario cambia un dato. Por eso abre rápido y no necesita el dataset: la carpeta `datos/` no es necesaria para la app.

### Archivos que necesita la app

| Archivo | Para qué |
|---|---|
| `app.py` | La aplicación |
| `requirements.txt` | Librerías y versiones exactas que instala Streamlit Cloud |
| `resultados/modelos.joblib` | Los tres modelos, sus umbrales y la lista de variables |
| `resultados/prueba.csv` | Puntajes de los 2.500 clientes de prueba, para la pestaña Campaña |
| `resultados/metricas.csv` | Métricas y matrices de confusión, para la pestaña Modelos |
| `personalizar.py` y `recursos/base_poster.pdf` | Pestaña Póster: genera el PDF con enlaces y códigos QR |
| `.streamlit/config.toml` | Colores y tipografía de la app |

---

## 2. Cómo está construido `app.py`, bloque por bloque

Los números de línea se refieren al `app.py` actual.

### 2.1 Importaciones y rutas (líneas 1–10)

```python
from pathlib import Path
import joblib, pandas as pd, numpy as np, streamlit as st, sklearn
ROOT = Path(__file__).resolve().parent   # carpeta donde está app.py
RES = ROOT/'resultados'                   # carpeta con modelos y CSV
```

`Path(__file__)` hace que la ruta funcione igual en Windows, en Mac y en el servidor Linux de Streamlit Cloud, sin importar desde dónde se lance la app.

### 2.2 Configuración de la página y estilos (líneas 11–38)

- `st.set_page_config(...)` define el título de la pestaña del navegador y el diseño ancho. **Debe ser la primera instrucción de Streamlit** del archivo.
- El bloque `st.markdown("""<style>...</style>""", unsafe_allow_html=True)` agrega CSS propio: el banner azul, las tarjetas (`.panel`, `.kpi`), las barras de riesgo (`.track`, `.fill`, `.mark`) y un ajuste para celulares (`@media`).

### 2.3 Funciones auxiliares (líneas 40–50)

| Función | Qué hace |
|---|---|
| `html(texto)` | Atajo para escribir HTML con estilo |
| `pct(x)` | Convierte 0,743 en `74,3 %`, con coma decimal |
| `num(x)` | Escribe miles con punto: `2.500` |
| `seccion(titulo, nota)` | Título y subtítulo con el estilo de la app |

### 2.4 Carga de los modelos con caché (líneas 52–66)

```python
@st.cache_resource
def cargar(_ruta, version):
    return joblib.load(_ruta)
```

- **Por qué la caché:** Streamlit vuelve a ejecutar *todo* el archivo cada vez que el usuario toca un control. `@st.cache_resource` hace que el modelo se cargue **una sola vez** y quede en memoria.
- `version` recibe la fecha de modificación del archivo. Si se reemplaza `modelos.joblib`, la caché se renueva sola.
- Si falta el archivo, la app muestra un error y se detiene con `st.stop()`.
- Si la versión de scikit-learn instalada no es la misma con la que se entrenó, muestra una advertencia. Por eso `requirements.txt` fija `scikit-learn==1.8.0`.
- Del paquete se extraen `modelos` (diccionario con los tres modelos), `campos` (las siete variables, en orden) y `principal` (la Red MLP).

### 2.5 Perfiles de ejemplo y estado de la sesión (líneas 67–76)

```python
ejemplos = {'Compra única': [118, 1, 145., 8, 0, 0, 0], ...}
def preset(nombre):
    for k, v in zip(campos, ejemplos[nombre]):
        st.session_state[k] = v
```

`st.session_state` es la memoria de la app entre ejecuciones. Cada campo numérico del simulador tiene una `key` con el nombre de su variable. Al pulsar un botón de perfil, `preset` escribe los siete valores y los campos se actualizan solos.

### 2.6 Encabezado y pestañas (líneas 78–81)

```python
sim, camp, comp, poster = st.tabs(['Simulador', 'Campaña', 'Modelos', 'Póster'])
```

Todo lo que se escribe dentro de `with sim:` aparece en la pestaña Simulador, y así con las demás.

### 2.7 Pestaña Simulador (líneas 82–126): predicción en tiempo real

1. **Entradas.** Siete `st.number_input`, uno por variable, con mínimos y máximos coherentes con el cuaderno. Por ejemplo, la recencia va de 1 a 180 porque la historia es de 180 días.
2. **Validaciones de negocio.** Antes de predecir se revisa que el perfil sea posible. Por ejemplo, recencia más amplitud no puede superar 180, y con una sola factura la amplitud debe ser 0. Si algo falla, se muestra `st.warning` y no se predice.
3. **Predicción.** Se arma una tabla de una fila con las siete variables, **en el mismo orden y con los mismos nombres del entrenamiento**:
   ```python
   X = pd.DataFrame([{k: st.session_state[k] for k in campos}])
   prob = m['estimador'].predict_proba(X)[0, 1]   # probabilidad de inactividad
   ```
   Como cada modelo es un *pipeline*, el logaritmo y la estandarización se aplican solos. No hay que repetirlos en la app.
4. **Umbral.** Si `prob >= m['umbral']`, la tarjeta se pinta naranja con la etiqueta *Alerta*. La marca vertical de la barra muestra el umbral elegido en validación.
5. **Aviso de rango.** Si el perfil supera los máximos vistos en entrenamiento (por ejemplo, más de 99 facturas), se advierte que el resultado es poco confiable.

### 2.8 Pestaña Campaña (líneas 127–151): simulación con cupo

- `st.selectbox` elige la regla de prioridad: uno de los tres modelos o *Solo recencia*.
- `st.slider` elige el porcentaje de la cartera a contactar, del 5 % al 100 %.
- Con `prueba.csv` se ordena a los 2.500 clientes por puntaje (`np.argsort`), se toman los primeros *k* y se cuenta cuántos fueron realmente inactivos. Es la misma función `campana` del cuaderno.
- Cuatro indicadores (KPI) y barras comparan todas las reglas frente al azar.

### 2.9 Pestaña Modelos (líneas 152–168): comparación

- `st.dataframe` muestra AUC, AP, umbral, precisión, sensibilidad, F1 y Brier desde `metricas.csv`.
- `st.table` muestra la matriz de confusión del modelo elegido en el selector.
- `st.download_button` permite descargar las métricas.

### 2.10 Pestaña Póster (líneas 169–183)

Un formulario (`st.form`) recibe los integrantes y los tres enlaces: repositorio, app y video. Al enviarlo, `personalizar.crear_pdf` valida que sean direcciones HTTPS públicas y devuelve el póster con enlaces clicables y códigos QR, listo para descargar.

> En la línea 172, el campo *Integrantes* ya trae por defecto los cuatro nombres del grupo (122 caracteres; el límite es 155). En el póster ocupan dos líneas bajo el título.

---

## 3. Versión mínima para entender la idea (40 líneas)

Este esqueleto hace lo esencial de la app: carga los modelos, pide las siete variables y muestra el riesgo de cada modelo. Sirve para explicar el concepto en la sustentación. **No reemplaza a `app.py`.** Se probó con los modelos reales del proyecto.

```python
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

RES = Path(__file__).resolve().parent / 'resultados'

@st.cache_resource                      # carga los modelos una sola vez
def cargar_modelos():
    return joblib.load(RES / 'modelos.joblib')

paquete = cargar_modelos()
modelos, variables = paquete['modelos'], paquete['variables']

st.title('Retención a 90 días')
pestana_sim, pestana_mod = st.tabs(['Simulador', 'Modelos'])

with pestana_sim:
    izq, der = st.columns(2)
    with izq:
        recencia = st.number_input('Días sin comprar', 1, 180, 30)
        frecuencia = st.number_input('Facturas de compra', 1, 500, 2)
        gasto = st.number_input('Gasto bruto (£)', 0.01, 999999.99, 500.0)
        productos = st.number_input('Productos distintos', 1, 5000, 20)
    with der:
        amplitud = st.number_input('Días entre primera y última compra', 0, 179, 30)
        cancelaciones = st.number_input('Cancelaciones', 0, 500, 0)
        no_laborales = st.number_input('Facturas en días no laborales', 0, 500, 0)
    # Mismo orden de columnas que en el entrenamiento
    X = pd.DataFrame([[recencia, frecuencia, gasto, productos, amplitud,
                       cancelaciones, no_laborales]], columns=variables)
    for nombre, m in modelos.items():
        prob = m['estimador'].predict_proba(X)[0, 1]
        estado = 'Alerta' if prob >= m['umbral'] else 'Sin alerta'
        st.write(f"**{nombre}:** {prob:.1%} · {estado} (umbral {m['umbral']:.0%})")
        st.progress(float(prob))

with pestana_mod:
    st.dataframe(pd.read_csv(RES / 'metricas.csv', index_col=0))
```

Con los valores por defecto, los tres modelos dan entre 49 % y 54 % sin alerta. Si se sube *Días sin comprar* a 170, los tres pasan a alerta: la MLP da 70,1 %.

---

## 4. Probar la app en el computador

Desde la carpeta del proyecto, con Python 3.12:

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS o Linux**

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python -m streamlit run app.py
```

Se abre en `http://localhost:8501`. En Windows también basta con hacer doble clic en `INICIAR_APP.bat`. Cada vez que se guarda `app.py`, Streamlit ofrece *Rerun* para ver el cambio.

---

## 5. Subir el proyecto a GitHub

### 5.1 Qué debe ir en el repositorio

```
aca1-retencion/                 ← raíz del repositorio
├── app.py
├── personalizar.py
├── entrenar.py
├── verificar.py
├── ACA1_Retencion.ipynb        ← cuaderno de entrega (obligatorio)
├── ACA1_Retencion_comentado.ipynb   (opcional, material de estudio)
├── requirements.txt
├── README.md
├── GUIA_APP_STREAMLIT.md
├── .gitignore
├── .streamlit/config.toml
├── recursos/base_poster.pdf
├── resultados/                 ← modelos.joblib y los CSV (obligatorio para la app)
└── datos/                      ← opcional: los Parquet ocupan unos 6 MB
```

- **No subir:** `.venv/`, `entrega/` ni archivos de credenciales. El `.gitignore` ya los excluye.
- **`datos/` es opcional.** El dataset vive en la carpeta compartida de Google Drive y la app no lo usa. Si no se sube, el cuaderno sigue siendo reproducible porque descarga el original de UCI y verifica su huella.
- **Si el cuaderno se volvió a ejecutar en Colab,** hay que descargar `resultados/` de la carpeta de Drive y reemplazar la del repositorio. Así la app usa exactamente los modelos de esa ejecución.

### 5.2 Opción A: desde la página de GitHub (sin comandos)

1. En GitHub, **New repository**, nombre `aca1-retencion`, visibilidad **Public** y sin README.
2. **Add file › Upload files** y arrastrar el contenido de la carpeta del proyecto, no la carpeta misma.
3. **Atención:** en macOS, el Finder oculta las carpetas que empiezan con punto, como `.streamlit`. Si no aparece en el repositorio, crear el archivo con **Add file › Create new file**, ruta `.streamlit/config.toml`, y pegar su contenido.
4. **Commit changes.**

### 5.3 Opción B: con Git desde la terminal

Reemplazar `USUARIO` por la cuenta de GitHub del grupo:

```bash
cd ruta/a/ACA1_Retencion
```

```bash
git init
```

```bash
git add .
```

```bash
git commit -m "ACA 1: retención a 90 días"
```

```bash
git branch -M main
```

```bash
git remote add origin https://github.com/USUARIO/aca1-retencion.git
```

```bash
git push -u origin main
```

Para invitar a los compañeros a editar: **Settings › Collaborators › Add people**.

---

## 6. Publicar en Streamlit Community Cloud

1. Entrar a [share.streamlit.io](https://share.streamlit.io/) con **Continue with GitHub** y autorizar el acceso a los repositorios.
2. Pulsar **Create app** y elegir la opción de desplegar desde GitHub.
3. Completar:
   - **Repository:** `USUARIO/aca1-retencion`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** un nombre corto, por ejemplo `aca1-retencion`
4. Abrir **Advanced settings** y elegir **Python 3.12**. Es la versión con la que se probaron los requisitos. No hace falta configurar *secrets*.
5. Pulsar **Deploy**. La primera instalación tarda unos minutos. Al terminar queda una dirección pública del tipo `https://aca1-retencion.streamlit.app`.
6. Abrir la dirección en una **ventana privada** para confirmar que cualquiera puede verla sin iniciar sesión.

Cada `git push` a `main`, o cada archivo editado en GitHub, vuelve a desplegar la app automáticamente. Guía oficial: [Deploy your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

---

## 7. Errores frecuentes

| Síntoma | Causa probable | Solución |
|---|---|---|
| *Faltan los modelos. Ejecuta python entrenar.py…* | No se subió `resultados/modelos.joblib` | Subir la carpeta `resultados/` completa |
| Aviso *La versión de scikit-learn difiere…* | El modelo se entrenó con otra versión, por ejemplo en Colab sin ejecutar la celda `%pip` | Volver a ejecutar el cuaderno con las versiones de `requirements.txt` |
| *ModuleNotFoundError* al desplegar | Falta una librería en `requirements.txt` | Agregarla con versión fija y hacer *push* |
| Error al instalar dependencias | Versión de Python distinta de 3.12 | Borrar la app en Streamlit Cloud y desplegarla de nuevo eligiendo 3.12 en **Advanced settings** |
| *FileNotFoundError* con una ruta que sí existe | Linux distingue mayúsculas: `Resultados/` no es `resultados/` | Respetar los nombres exactos |
| La app pide *Wake up* | Streamlit Cloud duerme las apps sin visitas | Pulsar el botón y esperar unos segundos, y abrirla antes de grabar el video |
| Colores distintos a los esperados | No se subió `.streamlit/config.toml` | Crearlo como se indica en 5.2 |

---

## 8. Lista de verificación final

- [ ] El repositorio es **público** y contiene el cuaderno, `app.py`, `requirements.txt` y `resultados/`.
- [ ] La app abre en una ventana privada y las cuatro pestañas funcionan.
- [ ] En el Simulador, *Compra única* da alerta y *Frecuente* no.
- [ ] El video de YouTube (de 3 a 5 minutos) es público y muestra la app en vivo.
- [ ] En la pestaña Póster se escribieron los **cuatro integrantes** y los tres enlaces, y se descargó el PDF.
- [ ] Los enlaces y los QR del PDF abren sin pedir permisos. Solo ese PDF se sube a Cdigital.
