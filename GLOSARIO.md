# Glosario Técnico — ModeloSentimientos

---

### Análisis de sentimientos
Tarea de NLP que clasifica un texto en categorías según la emoción u opinión expresada. En este proyecto: **POS** (positivo), **NEG** (negativo), **NEU** (neutro).

### Transformer
Arquitectura de red neuronal basada en el mecanismo de *atención* (attention), introducida en 2017 por Google. Es la base de modelos como BERT, GPT, RoBERTa y RoBERTuito. Procesa secuencias completas en paralelo en lugar de palabra por palabra.

### RoBERTuito
Modelo transformer pre-entrenado en ~500 millones de tweets en español. Es una variante de RoBERTa (a su vez una optimización de BERT). Entiende jerga, errores ortográficos, emoticonos y lenguaje informal de redes sociales.

### pysentimiento
Librería Python que simplifica el uso de modelos de NLP para español. Expone una API de alto nivel (`create_analyzer`) que internamente descarga el modelo de HuggingFace, lo tokeniza y ejecuta la inferencia con PyTorch.

### HuggingFace Hub / Transformers
Plataforma y ecosistema que aloja modelos pre-entrenados. La librería `transformers` descarga, cachea y ejecuta modelos con solo especificar su nombre (`pysentimiento/robertuito-sentiment-analysis`).

### PyTorch
Framework de deep learning desarrollado por Meta. En este proyecto actúa como *motor de ejecución*: maneja los tensores, el cómputo en GPU/CPU y el forward pass del modelo.

### Forward pass (inferencia)
Ejecución del modelo en modo evaluación (sin retropropagación): el texto de entrada pasa por todas las capas de la red y produce una salida (logits → softmax → probabilidades).

### Tokenización
Proceso de dividir un texto en unidades más pequeñas (tokens: palabras, subpalabras o caracteres) y convertirlas en IDs numéricos que el modelo entiende. Ej: `"Que chimba"` → `["Que", "chim", "##ba"]`.

### Logits / Softmax
- **Logits**: valores numéricos crudos que salen de la última capa del modelo (sin normalizar).
- **Softmax**: función que convierte logits en probabilidades que suman 1. Ej: `[2.1, -0.5, 0.3]` → `[0.78, 0.06, 0.16]`.

### Tensor
Estructura de datos fundamental de PyTorch (similar a un array de NumPy pero optimizado para GPU). Todo lo que entra y sale del modelo son tensores.

### Device (CPU / CUDA / MPS)
Dónde se ejecuta el modelo:
- **CPU**: procesador principal, lento para modelos grandes.
- **CUDA**: GPU de NVIDIA, mucho más rápida.
- **MPS**: GPU de Apple Silicon.

### F1 Macro
Métrica que promedia el F1 (media armónica entre precisión y recall) de cada clase por igual, sin importar cuántas muestras tenga cada clase. Útil cuando las clases están desbalanceadas.

### Matriz de confusión
Tabla que compara las predicciones contra los valores reales. Cada fila es la clase real, cada columna la clase predicha. Las diagonales son aciertos; fuera de la diagonal, errores.

### FastAPI
Framework Python moderno para crear APIs REST. Usa Pydantic para validación de datos y ASGI para alto rendimiento. Genera documentación Swagger automáticamente en `/docs`.

### Pydantic
Librería que define estructuras de datos con tipos y validación. Los `schemas` de la API (`PredictRequest`, `PredictResponse`) son modelos Pydantic.

### Streamlit
Framework para crear dashboards y apps de datos en Python puro. Usa `st.cache_resource` para cachear el modelo cargado y `st.session_state` para mantener el historial entre interacciones.

### ASGI / Uvicorn
- **ASGI**: estándar asíncrono para servidores web Python (sucesor de WSGI).
- **Uvicorn**: servidor ASGI de alto rendimiento que ejecuta la app FastAPI.

### CORS (Cross-Origin Resource Sharing)
Mecanismo que permite a un navegador web hacer peticiones a un dominio diferente. La API lo tiene configurado para aceptar cualquier origen (útil en desarrollo).

### Lifespan (FastAPI)
Contexto async que ejecuta código al iniciar y detener la aplicación. Se usa para cargar el modelo una sola vez al arrancar y liberarlo al detenerse.

### Mocking (en tests)
Técnica de testing que reemplaza componentes reales (como el modelo de HuggingFace) con objetos simulados (`MagicMock`). Permite ejecutar tests sin descargar modelos ni tener GPU.

### Docker / docker-compose
- **Docker**: empaqueta la aplicación y sus dependencias en una imagen aislada (contenedor).
- **docker-compose**: orquesta múltiples contenedores (API + Streamlit) con redes y volúmenes compartidos.

### TASS 2022
Dataset de referencia para análisis de sentimientos en español (Workshop on Semantic Analysis at SEPLN). Contiene tweets etiquetados como P/N/NONE (y variantes P+/N+). Se usa como fuente de datos de evaluación.

### Jupyter Notebook / IPython Kernel
Entorno interactivo para ejecutar código Python por celdas. El proyecto registra un kernel "sentimientos-es" para usarlo desde VS Code o Jupyter Lab.

### .env / dotenv
Archivo de texto plano con variables de entorno (`MODEL_NAME`, `DEVICE`, etc.). `python-dotenv` las carga automáticamente al iniciar la aplicación.
