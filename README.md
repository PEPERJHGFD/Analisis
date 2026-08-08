# Analisis
Herramienta de análisis de datos con Streamlit y Llama 3.2.

## Ejecutar

Instala las dependencias:

```bash
python -m pip install -r requirements.txt
```

Para usar el asistente local, instala [Ollama](https://ollama.com), inicia el servicio y descarga el modelo:

```bash
ollama serve
ollama pull llama3.2
```

En otra terminal, inicia la aplicación:

```bash
cd webapp
python -m streamlit run app.py
```

El asistente aparece en la sección "Habla con tus datos" y usa el resumen del CSV cargado como contexto.

## Ejecutar con Docker

Construye la imagen desde la raíz del proyecto:

```bash
docker build -t datalab .
```

Inicia la aplicación y publícala en el puerto `8501`:

```bash
docker run --rm -p 8501:8501 datalab
```

Abre <http://localhost:8501> en el navegador.

Para usar Ollama instalado en el equipo anfitrión, inicia Ollama configurado para aceptar conexiones externas:

```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
ollama pull llama3.2
```

En otra terminal, ejecuta el contenedor indicando la dirección del anfitrión:

```bash
docker run --rm -p 8501:8501 \
	--add-host=host.docker.internal:host-gateway \
	-e OLLAMA_URL=http://host.docker.internal:11434 \
	datalab
```
