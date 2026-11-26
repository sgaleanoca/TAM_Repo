# CircuitAI

## Descripción

CircuitAI es un chatbot académico especializado en Circuitos
y Dispositivos electrónicos, desarrollado como actividad de
la asignatura Teoría de Aprendizaje de Máquina (TAM) de la
Universidad Nacional de Colombia.

La aplicación utiliza un modelo de lenguaje ejecutado localmente
mediante Ollama, permitiendo responder preguntas relacionadas
con la asignatura y rechazar consultas fuera del dominio establecido.

La interfaz gráfica se implementó mediante Streamlit.

## Objetivo

Implementar un chatbot especializado mediante un modelo de
lenguaje local, capaz de recibir instrucciones, validar su
pertinencia temática, generar respuestas y presentarlas como
cadenas de texto (strings) en una interfaz web.

## Tecnologías utilizadas

- Python
- Ollama
- Qwen 2.5 1.5B
- LangChain
- Streamlit
- Subprocess
- Lubuntu

## Arquitectura del sistema

El funcionamiento de CircuitAI se divide en las siguientes etapas:

1. El usuario introduce una pregunta mediante Streamlit.
2. El modelo Qwen clasifica la pregunta mediante LangChain.
3. Si la pregunta pertenece al temario, Python ejecuta el modelo
   personalizado CircuitAI mediante subprocess.
4. La salida estándar del comando (stdout) se captura como string.
5. Streamlit presenta la respuesta al usuario.
6. Si la pregunta está fuera del temario, se devuelve un mensaje
   de rechazo predefinido.

## Estructura del proyecto

```text
CircuitAI/
├── Modelfile
├── app.py
├── modelo.py
├── prompts.py
├── requirements.txt
└── README.md
```

| Archivo | Descripción |
|---|---|
| Modelfile | Configuración persistente del modelo personalizado. |
| app.py | Interfaz gráfica desarrollada en Streamlit. |
| modelo.py | Clasificación temática y ejecución del modelo local. |
| prompts.py | Instrucciones del clasificador temático. |
| requirements.txt | Dependencias de Python. |
| README.md | Documentación del proyecto. |

## Entorno de desarrollo

La aplicación fue desarrollada en una máquina virtual
Lubuntu mediante VirtualBox, con los siguientes recursos:

- 4 procesadores virtuales.
- 6 GB de memoria RAM.
- Inferencia mediante CPU.

## Configuración del modelo

| Parámetro | Valor |
|---|---|
| Modelo base | Qwen 2.5 1.5B |
| Temperatura | 0.3 |
| Top P | 0.8 |
| Top K | 20 |
| Repeat penalty | 1.1 |
| Ventana de contexto | 2048 tokens |
| Hilos de procesamiento | 4 |
| Máximo de generación | 256 tokens |

La configuración se almacena mediante un Modelfile, evitando
tener que establecer manualmente los parámetros en cada ejecución.

## Instalación

### 1. Instalar Ollama

```bash
sudo apt update
sudo apt install -y curl zstd python3-venv
curl -fsSL https://ollama.com/install.sh | sh
```

### 2. Descargar el modelo base

```bash
ollama pull qwen2.5:1.5b
```

### 3. Crear el modelo personalizado

Desde la carpeta CircuitAI:

```bash
ollama create circuitai -f Modelfile
```

### 4. Crear el entorno virtual de Python

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5. Instalar las dependencias

```bash
pip install -r requirements.txt
```

## Ejecución

Verificar que el servicio de Ollama se encuentre activo:

```bash
systemctl is-active ollama
```

En caso de que esté detenido:

```bash
sudo systemctl start ollama
```

Activar el entorno virtual:

```bash
source .venv/bin/activate
```

Ejecutar la aplicación:

```bash
streamlit run app.py
```

Acceder desde el navegador a:

http://localhost:8501

## Comunicación con el modelo local

La generación de respuestas se realiza mediante la biblioteca
subprocess de Python, ejecutando directamente el comando:

```bash
ollama run circuitai "Explícame la ley de Ohm"
```

La respuesta se captura mediante:

```python
resultado = subprocess.run(
    ["ollama", "run", "circuitai", pregunta],
    capture_output=True,
    text=True,
    check=True,
    timeout=180
)

respuesta = resultado.stdout.strip()
```

El parámetro text=True permite obtener la salida del modelo
como una cadena de texto de tipo str, que posteriormente
se presenta en la interfaz de Streamlit.

## Restricción temática

Se utiliza una cadena de LangChain para clasificar las
preguntas mediante dos posibles etiquetas:

- VALIDO: pregunta relacionada con Circuitos y Dispositivos.
- INVALIDO: pregunta fuera del temario.

Cuando una pregunta se clasifica como inválida, la aplicación
devuelve el siguiente mensaje:

> Esta pregunta no hace parte del temario de Circuitos
> y Dispositivos.

## Pruebas funcionales

| Pregunta | Resultado observado |
|---|---|
| ¿Qué establece la ley de Ohm? | Respuesta correcta. |
| ¿Quién fue Napoleón? | Consulta rechazada. |
| Calcula la corriente para 12 V y 4 ohmios. | Resultado correcto: 3 A. |
| ¿Cómo se prepara una pizza? | Consulta rechazada. |

Las cuatro pruebas funcionales finales obtuvieron los resultados
esperados. Sin embargo, este conjunto reducido de pruebas no
representa una evaluación general de la precisión del modelo.

## Funcionamiento local

El modelo se ejecuta dentro del sistema operativo mediante
Ollama, sin necesidad de utilizar claves API ni servicios
externos para la inferencia.

Una vez descargado el modelo e instaladas las dependencias,
la arquitectura permite ejecutar la aplicación sin conexión
a internet.

## Limitaciones

- El modelo puede generar respuestas técnicamente incorrectas.
- El clasificador puede aceptar o rechazar preguntas erróneamente.
- La restricción temática no es infalible.
- El rendimiento depende de los recursos computacionales disponibles.
- Las preguntas se procesan de manera independiente.
- El modelo no fue reentrenado para esta actividad.

## Contexto académico

- Universidad Nacional de Colombia.
- Sede Manizales.
- Ingeniería Electrónica.
- Asignatura: Teoría de Aprendizaje de Máquina.
- Periodo académico: 2026-II.
