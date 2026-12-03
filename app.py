# Aplicación Streamlit: riesgo de salida de colaboradores (Empresa XYZ)
# Trabajo Final BPA - Grupo 5
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from procesamiento import COLUMNAS_ENTRADA, evaluar, factores_riesgo, nivel_riesgo, preparar, validar

CARPETA = Path(__file__).parent
COLORES = {'Alto': '#D9534F', 'Medio': '#F0AD4E', 'Bajo': '#5CB85C'}
ACCIONES = {
    'Alto':  'Acción de retención prioritaria: conversación con su jefe y RR.HH. en las próximas semanas.',
    'Medio': 'Seguimiento preventivo: revisar carga de trabajo y satisfacción en la próxima evaluación.',
    'Bajo':  'Sin acción especial: mantener el seguimiento habitual.',
}

st.set_page_config(page_title='Riesgo de salida | Empresa XYZ', page_icon='📊', layout='wide')


@st.cache_resource
def cargar_artefactos():
    modelo = joblib.load(CARPETA / 'modelo_final.pkl')
    parametros = pd.read_csv(CARPETA / 'parametros_escalador.csv', index_col=0)
    return modelo, parametros


modelo, parametros = cargar_artefactos()


def tarjeta_nivel(nivel, probabilidad):
    st.markdown(
        f"<div style='background:{COLORES[nivel]};color:white;padding:18px;border-radius:12px;text-align:center'>"
        f"<div style='font-size:15px'>Nivel de riesgo</div>"
        f"<div style='font-size:34px;font-weight:700'>{nivel}</div>"
        f"<div style='font-size:15px'>Probabilidad de salida: {probabilidad:.1%}</div></div>",
        unsafe_allow_html=True)


st.title('Riesgo de salida de colaboradores')
st.caption('Empresa XYZ · Modelo: Regresión Logística optimizada · Uso exclusivo de Recursos Humanos')

tab_uno, tab_lista, tab_modelo = st.tabs(['Evaluar un colaborador', 'Evaluar una lista (CSV)', 'Acerca del modelo'])

# ---------------------------------------------------------------- 1. Un colaborador
with tab_uno:
    with st.form('formulario'):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader('Perfil')
            edad = st.number_input('Edad', 18, 60, 30)
            estado_civil = st.selectbox('Estado civil', ['Soltero', 'Casado', 'Divorciado'])
            campo = st.selectbox('Campo de estudio', ['Life Sciences', 'Medical', 'Marketing',
                                                      'Technical Degree', 'Human Resources', 'Other'])
            departamento = st.selectbox('Departamento', ['Research & Development', 'Sales', 'Human Resources'])
        with c2:
            st.subheader('Trayectoria y jornada')
            experiencia = st.number_input('Años de experiencia laboral total', 0, 40, 5)
            antiguedad = st.number_input('Años en la empresa', 0, 40, 2)
            horas = st.slider('Horas trabajadas por día (promedio)', 4.0, 12.0, 8.5, 0.1)
            ausencias = st.slider('Días sin marcación en el año', 0.0, 30.0, 12.0, 0.5)
            viajes = st.selectbox('Viajes de negocio', ['No viaja', 'Viaja poco', 'Viaja frecuentemente'])
        with c3:
            st.subheader('Satisfacción')
            st.caption('Encuesta: 1 = baja, 4 = muy alta')
            amb = st.select_slider('Satisfacción con el ambiente', [1, 2, 3, 4], 3)
            lab = st.select_slider('Satisfacción laboral', [1, 2, 3, 4], 3)
            bal = st.select_slider('Balance vida-trabajo', [1, 2, 3, 4], 3)
        enviado = st.form_submit_button('Calcular riesgo', type='primary', width='stretch')

    if enviado:
        colaborador = pd.DataFrame([{
            'Age': edad, 'TotalWorkingYears': experiencia, 'YearsAtCompany': antiguedad,
            'AvgWorkingHours': horas, 'AbsenceDays': ausencias,
            'BusinessTravel': {'No viaja': 'Non-Travel', 'Viaja poco': 'Travel_Rarely',
                               'Viaja frecuentemente': 'Travel_Frequently'}[viajes],
            'EnvironmentSatisfaction': amb, 'JobSatisfaction': lab, 'WorkLifeBalance': bal,
            'MaritalStatus': {'Soltero': 'Single', 'Casado': 'Married', 'Divorciado': 'Divorced'}[estado_civil],
            'EducationField': campo, 'Department': departamento}])
        errores = validar(colaborador)
        if experiencia < antiguedad:
            errores.append('Los años en la empresa no pueden superar la experiencia laboral total.')
        if errores:
            for e in errores:
                st.error(e)
        else:
            X = preparar(colaborador, parametros)
            probabilidad = modelo.predict_proba(X)[0, 1]
            nivel = nivel_riesgo(probabilidad)
            izq, der = st.columns([1, 2])
            with izq:
                tarjeta_nivel(nivel, probabilidad)
            with der:
                st.markdown('**Factores que más elevan su riesgo**')
                factores = factores_riesgo(modelo, X, 3)[0]
                if factores:
                    for i, f in enumerate(factores, 1):
                        st.markdown(f'{i}. {f}')
                else:
                    st.markdown('Ninguna variable eleva su riesgo por encima del promedio.')
                st.info(ACCIONES[nivel])
            st.caption('El estado civil ayuda a entender el riesgo, pero no debe usarse como base '
                       'para decisiones sobre la persona (restricción R5).')

# ---------------------------------------------------------------- 2. Lista de colaboradores
with tab_lista:
    st.markdown('Sube un archivo CSV con una fila por colaborador y estas columnas '
                '(mismos nombres y valores que el dataset original):')
    st.markdown(' · '.join(f'`{c}`' for c in ['EmployeeID (opcional)'] + COLUMNAS_ENTRADA))
    ejemplo = CARPETA / 'ejemplo_colaboradores.csv'
    if ejemplo.exists():
        st.download_button('Descargar archivo de ejemplo', ejemplo.read_bytes(),
                           'ejemplo_colaboradores.csv', 'text/csv')
    archivo = st.file_uploader('Archivo CSV', type='csv')
    if archivo is not None:
        datos = pd.read_csv(archivo)
        errores = validar(datos)
        if errores:
            for e in errores:
                st.error(e)
        else:
            resultado = evaluar(modelo, parametros, datos)
            resultado.index = resultado.index + 1
            resultado.index.name = 'Prioridad'
            conteo = resultado['Nivel de riesgo'].value_counts()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Colaboradores evaluados', len(resultado))
            m2.metric('Riesgo Alto', int(conteo.get('Alto', 0)))
            m3.metric('Riesgo Medio', int(conteo.get('Medio', 0)))
            m4.metric('Riesgo Bajo', int(conteo.get('Bajo', 0)))
            filtro = st.multiselect('Mostrar niveles', ['Alto', 'Medio', 'Bajo'], ['Alto', 'Medio', 'Bajo'])
            vista = resultado[resultado['Nivel de riesgo'].isin(filtro)]
            columnas = [c for c in ['EmployeeID', 'Department', 'Probabilidad de salida',
                                    'Nivel de riesgo', 'Factor principal de riesgo'] if c in vista.columns]
            st.dataframe(vista[columnas].style.map(
                lambda v: f'color:{COLORES.get(v, "inherit")};font-weight:600', subset=['Nivel de riesgo']).format({'Probabilidad de salida': '{:.3f}'}),
                width='stretch', height=420)
            st.download_button('Descargar lista priorizada', resultado.to_csv().encode('utf-8-sig'),
                               'lista_priorizada.csv', 'text/csv', type='primary')

# ---------------------------------------------------------------- 3. Acerca del modelo
with tab_modelo:
    st.subheader('Modelo')
    st.markdown('Regresión Logística optimizada (C = 10, penalización L1, pesos de clase {0:1, 1:4}), '
                'entrenada con 1 176 colaboradores y evaluada con 294 que el modelo no vio.')
    st.table(pd.DataFrame({
        'Métrica': ['Recall', 'Precision', 'F1', 'ROC-AUC', 'Especificidad'],
        'Conjunto de prueba': ['0.596', '0.389', '0.471', '0.786', '0.822']}).set_index('Métrica'))
    st.subheader('Niveles de riesgo')
    st.markdown('- **Alto**: probabilidad ≥ 0.5 (umbral de decisión del modelo).\n'
                '- **Medio**: probabilidad entre 0.3 y 0.5.\n'
                '- **Bajo**: probabilidad menor a 0.3.')
    st.subheader('Uso responsable')
    st.markdown('- El resultado es una alerta para conversar con el colaborador, no una decisión automática.\n'
                '- El modelo se entrenó con datos históricos de la empresa; debe reentrenarse si cambian '
                'las condiciones de trabajo.\n'
                '- Contactando al 10 % de colaboradores con mayor riesgo se alcanza cerca del 40 % de las salidas.')
