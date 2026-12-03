# Preparación de los datos de un colaborador para el modelo final.
# Repite exactamente los pasos de la sección 2.4 del Hito 1:
# Ordinal Encoding, logaritmo, estandarización (con la media y desviación de train),
# One-Hot Encoding y las dos variables nuevas (Overtime y LowSatisfaction).
import numpy as np
import pandas as pd

ORDEN_VIAJES = {'Non-Travel': 0, 'Travel_Rarely': 1, 'Travel_Frequently': 2}
COLS_LOG = ['TotalWorkingYears', 'YearsAtCompany']
COLS_ESCALAR = ['Age', 'TotalWorkingYears', 'YearsAtCompany', 'AvgWorkingHours', 'AbsenceDays',
                'BusinessTravel', 'EnvironmentSatisfaction', 'JobSatisfaction', 'WorkLifeBalance']
SATISFACCION = ['EnvironmentSatisfaction', 'JobSatisfaction', 'WorkLifeBalance']

# Categorías en orden alfabético: la primera es la que eliminó drop_first=True
CATEGORIAS = {
    'MaritalStatus':  ['Divorced', 'Married', 'Single'],
    'EducationField': ['Human Resources', 'Life Sciences', 'Marketing', 'Medical', 'Other', 'Technical Degree'],
    'Department':     ['Human Resources', 'Research & Development', 'Sales'],
}

COLUMNAS_ENTRADA = ['Age', 'TotalWorkingYears', 'YearsAtCompany', 'AvgWorkingHours', 'AbsenceDays',
                    'BusinessTravel', 'EnvironmentSatisfaction', 'JobSatisfaction', 'WorkLifeBalance',
                    'MaritalStatus', 'EducationField', 'Department']

COLUMNAS_MODELO = COLS_ESCALAR + [f'{v}_{c}' for v, cats in CATEGORIAS.items() for c in cats[1:]] \
                  + ['Overtime', 'LowSatisfaction']

# Rangos válidos (los observados en el dataset limpio)
RANGOS = {'Age': (18, 60), 'TotalWorkingYears': (0, 40), 'YearsAtCompany': (0, 40),
          'AvgWorkingHours': (4, 12), 'AbsenceDays': (0, 30),
          'EnvironmentSatisfaction': (1, 4), 'JobSatisfaction': (1, 4), 'WorkLifeBalance': (1, 4)}

# Cómo se explica cada variable cuando ELEVA el riesgo
ETIQUETAS_RIESGO = {
    'Age': 'Mayor edad', 'TotalWorkingYears': 'Poca experiencia laboral',
    'YearsAtCompany': 'Pocos años en la empresa', 'AvgWorkingHours': 'Muchas horas trabajadas',
    'AbsenceDays': 'Más días sin marcación', 'BusinessTravel': 'Viaja con frecuencia',
    'EnvironmentSatisfaction': 'Baja satisfacción con el ambiente',
    'JobSatisfaction': 'Baja satisfacción laboral', 'WorkLifeBalance': 'Bajo balance vida-trabajo',
    'MaritalStatus_Married': 'Casado', 'MaritalStatus_Single': 'Soltero',
    'Overtime': 'Sobretiempo (más de 8 h diarias)', 'LowSatisfaction': 'Alguna satisfacción en nivel 1'}


def validar(datos):
    """Devuelve una lista de errores (vacía si los datos son válidos)."""
    errores = []
    faltan = [c for c in COLUMNAS_ENTRADA if c not in datos.columns]
    if faltan:
        return ['Faltan columnas: ' + ', '.join(faltan)]
    if datos[COLUMNAS_ENTRADA].isnull().any().any():
        errores.append('Hay celdas vacías en las columnas requeridas.')
    for col, (minimo, maximo) in RANGOS.items():
        valores = pd.to_numeric(datos[col], errors='coerce')
        if valores.isnull().any() or (valores < minimo).any() or (valores > maximo).any():
            errores.append(f'{col} debe ser un número entre {minimo} y {maximo}.')
    if not datos['BusinessTravel'].isin(ORDEN_VIAJES).all():
        errores.append('BusinessTravel debe ser: ' + ', '.join(ORDEN_VIAJES))
    for var, cats in CATEGORIAS.items():
        if not datos[var].isin(cats).all():
            errores.append(f'{var} debe ser: ' + ', '.join(cats))
    return errores


def preparar(datos, parametros):
    """Transforma los datos originales de uno o varios colaboradores en las 20 columnas del modelo.
    parametros: tabla parametros_escalador.csv (media y desviación de train por columna)."""
    d = datos.reset_index(drop=True)
    X = d[['Age', 'TotalWorkingYears', 'YearsAtCompany', 'AvgWorkingHours', 'AbsenceDays']].astype(float)
    X['BusinessTravel'] = d['BusinessTravel'].map(ORDEN_VIAJES).astype(float)
    X[SATISFACCION] = d[SATISFACCION].astype(float)
    X[COLS_LOG] = np.log1p(X[COLS_LOG])
    X[COLS_ESCALAR] = (X[COLS_ESCALAR] - parametros['Media (train)']) / parametros['Desv. estándar (train)']
    for var, cats in CATEGORIAS.items():
        for cat in cats[1:]:
            X[f'{var}_{cat}'] = (d[var] == cat).astype(int)
    X['Overtime'] = (d['AvgWorkingHours'] > 8).astype(int)
    X['LowSatisfaction'] = (d[SATISFACCION] == 1).any(axis=1).astype(int)
    return X[COLUMNAS_MODELO]


def nivel_riesgo(probabilidad):
    """Alto (>= 0.5), Medio (0.3 a 0.5) o Bajo (< 0.3)."""
    if probabilidad >= 0.5:
        return 'Alto'
    if probabilidad >= 0.3:
        return 'Medio'
    return 'Bajo'


def factores_riesgo(modelo, X, n=3):
    """Para cada colaborador, las n variables que más elevan su probabilidad (coeficiente x valor)."""
    aportes = X.values * modelo.coef_[0]
    resultado = []
    for fila in aportes:
        orden = np.argsort(-fila)
        resultado.append([ETIQUETAS_RIESGO.get(X.columns[i], X.columns[i]) for i in orden[:n] if fila[i] > 0])
    return resultado


def evaluar(modelo, parametros, datos):
    """Devuelve los datos con la probabilidad, el nivel de riesgo y el factor principal."""
    X = preparar(datos, parametros)
    probabilidad = modelo.predict_proba(X)[:, 1]
    resultado = datos.reset_index(drop=True).copy()
    resultado['Probabilidad de salida'] = probabilidad.round(3)
    resultado['Nivel de riesgo'] = [nivel_riesgo(p) for p in probabilidad]
    resultado['Factor principal de riesgo'] = [f[0] if f else '—' for f in factores_riesgo(modelo, X, 1)]
    return resultado.sort_values('Probabilidad de salida', ascending=False).reset_index(drop=True)
