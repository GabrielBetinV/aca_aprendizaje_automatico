# ¿A quién contactar antes de que deje de comprar?

**ACA 1 · Aprendizaje Automático · Especialización en Inteligencia Artificial, CUN**  
Docente: Hamilton Rivera Flor

**Integrantes:** Gabril Antonio Betin Valdes · Jenny Carolina Pedraza López · Kevin David Acero Rodríguez · John Alexander Mendoza Sanabria · Santiago Loaiza Sanchez

Una tienda en línea solo puede contactar a 500 de sus 2.500 compradores activos. El proyecto predice qué clientes podrían pasar 90 días sin comprar y compara tres modelos: regresión logística, Random Forest y una red neuronal MLP.

## Enlaces

- **Aplicación:** [abrir en Streamlit](https://acaaprendizajeautomatico-gs6yhpbvrd8rp7eccgt5fc.streamlit.app/)
- **Video de sustentación:** [ver en YouTube](https://youtu.be/TRQl-gzLzik)
- **Cuaderno:** [ACA1_Retencion.ipynb](ACA1_Retencion.ipynb)

## Contenido

| Archivo | Descripción |
|---|---|
| `ACA1_Retencion.ipynb` | Exploración, limpieza, entrenamiento y evaluación de los tres modelos |
| `app.py` | Aplicación con simulador, campaña y comparación de modelos |
| `requirements.txt` | Librerías y versiones |
| `resultados/` | Modelos entrenados, métricas y predicciones de prueba que usa la aplicación |

## Abrir la aplicación en el computador

Con Python 3.12, desde la carpeta del proyecto:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Datos

Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Si no encuentra los datos, el cuaderno los descarga de UCI. El calendario de festivos proviene de [Holidays](https://holidays.readthedocs.io/en/latest/).

Es un ejercicio académico con datos de 2009 a 2011. Los puntajes estiman inactividad en esta tienda y no demuestran que contactar a un cliente lo haga volver.
