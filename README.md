# Prueba Técnica MLOps - Modelo de Predicción de Éxito de Películas

Este repositorio contiene la solución a la prueba técnica de MLOps. El objetivo es predecir si una película será exitosa (`vote_average > 8`) utilizando un modelo de clasificación (Random Forest).

## Estructura del Proyecto
```
.
├── .github/            # Workflows de GitHub Actions
├── data/               # Datos crudos (movies.csv)
├── src/                # Código fuente
│   ├── api.py          # API REST con FastAPI
│   ├── config.py       # Configuraciones y constantes
│   ├── data_quality.py # Validaciones de datos
│   ├── train.py        # Entrenamiento del modelo
│   └── evaluate.py     # Evaluación y Quality Gate
├── pipelines/          # Definición de Pipelines CI/CD
│   └── azure-pipelines.yml
├── artifacts/          # Metadatos generados (modelo, datos test)
└── requirements.txt    # Dependencias
```

## Parte 1: Modelado
- **Problema**: Clasificación Binaria.
- **Target**: `is_successful` (1 si promedio de votos > 8, sino 0).
- **Algoritmo**: Random Forest Classifier. Se eligió por ser un modelo versátil, robusto a outliers y no requerir escalado exhaustivo de datos.
- **Variables**: `budget`, `revenue`, `runtime`, `popularity`.

## Parte 2: Calidad de Datos & Pipeline
El pipeline está diseñado para fallar si no se cumplen ciertos criterios de calidad (Quality Gates).

1. **Calidad de Datos (`src/data_quality.py`)**:
   - **Completitud**: Falla si hay > 5% de nulos en columnas críticas.
   - **Unicidad**: Falla si hay duplicados en el ID.
   - **Validez**: Verifica rangos lógicos (ej. votos entre 0-10).

2. **Evaluación (`src/evaluate.py`)**:
   - Calcula Accuracy y F1-Score.
   - **Quality Gate**: El pipeline falla si el Accuracy es menor a 0.5 (Umbral demostrativo).

## Ejecución Local

1. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

2. Ejecutar chequeo de calidad de datos:
   ```bash
   python -m src.data_quality
   ```

3. Entrenar el modelo:
   ```bash
   python -m src.train
   ```

4. Evaluar el modelo:
   ```bash
   python -m src.evaluate
   ```

## Integración en Azure (Databricks + DevOps)

### Estrategia de Despliegue
1. **Repositorio**: Azure Repos alojando este código.
2. **Entrenamiento (CI)**:
   - Al hacer PR a `main`, Azure Pipelines dispara el job de validación.
   - Ejecuta `python -m src.data_quality` para asegurar que los nuevos datos son válidos.
   - Ejecuta `python -m src.train` y `python -m src.evaluate`. Si las métricas no cumplen el umbral, el PR se bloquea.
   - Registra el modelo en **MLflow Model Registry** si pasa las pruebas.
3. **Despliegue (CD)**:
   - Una vez mergeado, un Release Pipeline toma el modelo registrado.
   - Despliega el modelo como un endpoint REST en **Azure Machine Learning** (ACI o AKS) o **Databricks Model Serving**.

### Opción B: GitHub Actions (Demo)
Si subes este repositorio a GitHub, se ejecutará automáticamente el archivo `.github/workflows/ci.yml` (que he creado como espejo del pipeline de Azure) para que puedas ver los checks en verde en la pestaña "Actions" de tu repositorio.

## Parte 5: API Rest (Plus)
Se incluye un servicio REST construido con **FastAPI** para consumir el modelo.

### Ejecución de la API
1. Instalar dependencias adicionales:
   ```bash
   pip install fastapi uvicorn pydantic
   ```
   *(Ya incluidas en requirements.txt)*

2. Iniciar el servidor localmente:
   ```bash
   uvicorn src.api:app --reload
   ```

3. Probar endpoint:
   - **URL**: `http://127.0.0.1:8000/predict`
   
   **Caso 1: Película Exitosa (Probabilidad Alta)**
   ```json
   {
     "budget": 200000000,
     "revenue": 800000000,
     "runtime": 140,
     "popularity": 85.5
   }
   ```
   *Respuesta esperada*: `{"is_successful": 1, ...}`

   **Caso 2: Película No Exitosa (Probabilidad Baja)**
   ```json
   {
     "budget": 1000000,
     "revenue": 500000,
     "runtime": 90,
     "popularity": 2.5
   }
   ```
   *Respuesta esperada*: `{"is_successful": 0, ...}`

## Nota Técnica: Pandas vs PySpark
Para este ejercicio se utilizó **Pandas** dado que el dataset es manejable en memoria y simplifica la configuración del entorno de desarrollo sin dependencias de Java/Hadoop. 
Para un entorno productivo con "Big Data" (TB/PB de información), la arquitectura debería migrar a **PySpark** (en Databricks o Synapse) para aprovechar el procesamiento distribuido.
