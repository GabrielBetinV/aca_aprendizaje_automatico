# ACA 1 · ¿Quién dejará de comprar en los próximos 90 días?

**Integrantes:** Gabril Antonio Betin Valdes · Jenny Carolina Pedraza López · Kevin David Acero Rodríguez · John Alexander Mendoza Sanabria  
**CUN · Especialización en Inteligencia Artificial**  
Aprendizaje Automático. Tema 2, CRM y retención. Docente Hamilton Rivera Flor.

La tienda del ejercicio solo puede contactar al 20 % de la cartera. El proyecto compara tres modelos con una regla que selecciona los clientes con más días sin comprar. La aplicación incluye los modelos entrenados y funciona sin descargar el Excel ni ejecutar el notebook.

## 1. Abrir la aplicación en Windows

1. Extrae el ZIP completo en una carpeta local. Como ejemplo, usa `C:\ACA1`. Conserva las subcarpetas.
2. Usa **Python 3.12 de 64 bits**. En PowerShell, comprueba la instalación con `py -3.12 --version`. Si hace falta, descarga [Python para Windows](https://www.python.org/downloads/windows/).
3. Haz doble clic en **INICIAR_APP.bat**. La primera ejecución crea un entorno local e instala las dependencias desde Internet. Deja abierta la consola mientras usas la aplicación.
4. Si el navegador no se abre solo, copia la dirección local que muestra Streamlit. Normalmente es [http://localhost:8501](http://localhost:8501). Para detener la aplicación, vuelve a la consola y presiona Ctrl+C.

Si prefieres la terminal, abre la carpeta que contiene `app.py` en el explorador de Windows. Escribe `powershell` en la barra de dirección y pulsa Enter. Ejecuta en orden estos comandos.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

En macOS o Linux, usa `python3.12 -m venv .venv` y sustituye la ruta de Python de los dos últimos comandos por `.venv/bin/python`. Si el puerto 8501 está ocupado, añade `--server.port 8502` al comando de Streamlit.

## 2. Recorrido para la sustentación

- **Modelos.** Muestra AUC, sensibilidad, F1 y matriz de confusión. Selecciona el bosque para identificar 821 verdaderos positivos y 697 falsas alertas.
- **Simulador.** Pulsa *Compra única* y luego *Frecuente*. Los puntajes de la MLP cambian del 74,3 % al 8,9 %. Son perfiles ilustrativos. Si se introduce un historial imposible, la aplicación solicita corregirlo.
- **Campaña.** Con un cupo del 20 %, la MLP identifica 307 inactivos, el bosque 313 y la regla de recencia 312. El azar produciría 199 en promedio. Modifica la capacidad para ver cómo cambia el resultado. La selección por cupo usa el orden de los puntajes, independientemente del umbral de alerta individual.
- **Póster.** Permite introducir integrantes y enlaces, y descargar una versión con tres códigos QR y enlaces clicables.

## 3. Reproducir los modelos

En la misma carpeta, con el entorno de la sección 1 creado, puedes abrir el notebook en JupyterLab.

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab ipykernel
.\.venv\Scripts\python.exe -m jupyterlab ACA1_Retencion.ipynb
```

**En Google Colab con la carpeta compartida del grupo.** Agrega en *Mi unidad* un acceso directo a la carpeta compartida `grupo_trabajo_cun_Nube_y_aprendizaje_automatico`, sin cambiarle el nombre, y deja en `aprendizaje_automatico/aca_1/datos/` los dos Parquet. Abre el cuaderno en Colab, quita el `#` de la celda `%pip`, ejecútala y reinicia la sesión. El cuaderno detecta Colab, conecta Drive y trabaja en `/content/drive/MyDrive/grupo_trabajo_cun_Nube_y_aprendizaje_automatico/aprendizaje_automatico/aca_1`. Al terminar, descarga `resultados/` y reemplázala en el repositorio. `ACA1_Retencion_comentado.ipynb` tiene el mismo código con un comentario por línea, como material de estudio.

Ejecuta las celdas en orden. Las tablas de `datos/` son las dos hojas completas en formato Parquet. Si no están disponibles, el código descarga el original de UCI, verifica la huella del Excel y reconstruye las tablas. Si no puedes descargarlo automáticamente, coloca el Excel original descomprimido en `datos/online_retail_II.xlsx`.

Como alternativa, para regenerar los modelos y los CSV desde PowerShell, cierra Streamlit y ejecuta los siguientes comandos. Vuelve a abrir la app después del entrenamiento.

```powershell
.\.venv\Scripts\python.exe entrenar.py
.\.venv\Scripts\python.exe verificar.py
```

Los dos caminos escriben en `resultados/`. Usa únicamente el archivo Joblib que generaste o que acompaña a este proyecto. Los datos son históricos y los resultados de referencia pueden variar levemente con otras versiones. El póster y el guion corresponden a la ejecución incluida. Si cambias los datos, la semilla o los modelos, actualiza también esas cifras y capturas.

## 4. Publicar y completar la entrega

Según la sección 4 de la guía, a Cdigital se sube **solo el PDF del póster**. Los enlaces deben permitir abrir el repositorio, la aplicación y el video público de YouTube.

1. Revisa los integrantes en el notebook, la app y este documento. Crea un repositorio público en GitHub para el proyecto. Sube el contenido del proyecto descomprimido. Deja `app.py`, `personalizar.py`, `entrenar.py`, el notebook y `requirements.txt` en la raíz. Conserva `.streamlit/`, `recursos/`, `resultados/` y `datos/`. Omite la carpeta local `.venv/`, archivos de credenciales y la carpeta privada de preparación `entrega/`.
2. En [Streamlit Community Cloud](https://share.streamlit.io/), selecciona **Create app**, el repositorio, la rama correspondiente y `app.py`. En las opciones avanzadas elige Python 3.12 y despliega. Verifica que la URL sea pública. Consulta la [guía oficial de despliegue](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
3. Graba una sustentación de 3 a 5 minutos con la demostración en vivo. Usa el guion de `entrega/` como apoyo y publica el video en YouTube con visibilidad pública.
4. Abre la pestaña **Póster**. Confirma los nombres y pega las tres direcciones HTTPS. El repositorio debe contener el notebook. Pulsa **Preparar PDF** y luego **Descargar póster con enlaces y códigos QR**. El formulario comprueba el formato de las direcciones. La disponibilidad y los permisos se verifican por separado.
5. Abre los tres enlaces del PDF en una ventana privada, escanea los QR y verifica que cualquiera pueda acceder sin solicitar permiso. Sube a Cdigital el PDF recién generado. La copia con campos vacíos sirve como versión de trabajo.

## 5. Datos y límites

Fuente original de Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Las hojas se convirtieron a Parquet y se normalizaron tipos. Se retiraron solapamientos, se depuraron líneas y se agregaron variables por cliente y fecha. El calendario deriva de [Holidays](https://holidays.readthedocs.io/en/latest/) para Inglaterra como aproximación al Reino Unido.

Los 90 días de inactividad se miden en esta tienda. Los puntajes no predicen una baja definitiva ni permiten calcular ventas salvadas. El modelo sobreestima el riesgo medio en prueba. Antes de usarlo en otro negocio hay que comprobarlo con datos recientes y medir el efecto del contacto con un grupo de control.
