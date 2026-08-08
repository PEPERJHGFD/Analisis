import ast
import builtins
import contextlib
import io
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import requests
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
	accuracy_score,
	confusion_matrix,
	f1_score,
	mean_absolute_error,
	mean_squared_error,
	r2_score,
	silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="DataLab / estudio de datos", page_icon="◈", layout="wide")

st.markdown(
	"""
	<style>
	@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

	:root { --ink:#697586; --paper:#fff9f7; --line:#eadde2; --muted:#8993a2; --pink:#f4c2d0; --blue:#c5e0f7; --mint:#d7eee4; --yellow:#f9e6a9; --white:#ffffff; }
	.stApp { background:var(--paper); color:var(--ink); }
	.stApp:before { content:""; position:fixed; inset:0; pointer-events:none; opacity:.28; background-image:radial-gradient(#efdfe5 1px, transparent 1px); background-size:22px 22px; mask-image:linear-gradient(to bottom,black,transparent 76%); }
	[data-testid="stHeader"] { background:transparent; }
	.block-container { max-width:1400px; padding:32px 5vw 72px; }
	body, p, span, label, input, textarea, button, select, table, li, .stMarkdown { font-family:'DM Sans',sans-serif !important; color:var(--ink) !important; }
	h1,h2,h3,h4,h5,h6 { font-family:'Space Grotesk',sans-serif !important; color:var(--ink) !important; letter-spacing:-.03em; }
	h1 { font-size:clamp(42px,6vw,84px) !important; line-height:.92 !important; margin:0 !important; }
	h2 { font-size:28px !important; margin-top:0 !important; }
	h3 { font-size:18px !important; }
	[data-testid="stSidebar"] { background:#fff3f6; border-right:1px solid var(--line); }
	[data-testid="stSidebar"] * { color:var(--ink) !important; }
	[data-testid="stSidebar"] .stButton button { background:var(--pink) !important; color:var(--ink) !important; }
	[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background:#ffffff !important; border:1px dashed #e4b9c8 !important; }
	.eyebrow { font:600 12px 'IBM Plex Mono',monospace; letter-spacing:.12em; text-transform:uppercase; color:#d77f9a; }
	.hero { display:flex; justify-content:space-between; align-items:flex-end; gap:32px; padding:28px 0 42px; border-bottom:1px solid var(--line); }
	.hero-copy { max-width:760px; }
	.hero-copy p { max-width:600px; color:var(--muted) !important; font-size:17px; margin:22px 0 0; }
	.hero-mark { width:142px; height:142px; flex:0 0 auto; background:var(--pink); border:1px solid #e4b9c8; border-radius:32px; display:grid; place-items:center; font:600 48px 'IBM Plex Mono'; transform:rotate(4deg); box-shadow:0 12px 28px rgba(220,164,184,.22); }
	.section-intro { display:flex; justify-content:space-between; align-items:baseline; margin:48px 0 18px; border-bottom:1px solid var(--line); padding-bottom:12px; }
	.section-number { font:500 13px 'IBM Plex Mono'; color:var(--muted); }
	.panel { background:var(--white); border:1px solid var(--line); border-radius:18px; padding:22px; box-shadow:0 8px 24px rgba(214,188,199,.16); }
	.panel-accent { border-top:10px solid var(--pink); }
	.panel-blue { border-top:10px solid var(--blue); }
	.panel-yellow { border-top:10px solid var(--yellow); }
	.panel-mint { border-top:10px solid var(--mint); }
	.stat { background:var(--white); border:1px solid var(--line); border-radius:16px; padding:16px 18px; min-height:100px; box-shadow:0 6px 18px rgba(214,188,199,.12); }
	.stat-label { font:500 11px 'IBM Plex Mono'; text-transform:uppercase; color:var(--muted); }
	.stat-value { display:block; font:600 32px 'Space Grotesk'; margin-top:10px; }
	.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
	.stTabs [data-baseweb="tab"] { height:50px; padding:0 22px; font:600 13px 'IBM Plex Mono' !important; text-transform:uppercase; border:1px solid transparent; border-radius:14px 14px 0 0; }
	.stTabs [aria-selected="true"] { background:var(--pink); color:var(--ink) !important; border-color:#e4b9c8; }
	.stTabs [aria-selected="true"] * { color:var(--ink) !important; }
	.stButton button, .stDownloadButton button { background:var(--pink) !important; color:var(--ink) !important; border:1px solid #e4b9c8 !important; border-radius:12px !important; box-shadow:0 5px 12px rgba(220,164,184,.2); font:600 12px 'IBM Plex Mono' !important; min-height:42px; }
	.stButton button:hover, .stDownloadButton button:hover { background:var(--blue) !important; transform:translateY(-1px); box-shadow:0 7px 14px rgba(161,194,222,.25); }
	.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div, [data-testid="stNumberInput"] input { background:var(--white) !important; border:1px solid var(--line) !important; border-radius:12px !important; color:var(--ink) !important; }
	[data-testid="stFileUploader"] { background:transparent; }
	[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
	[data-testid="stMetric"] { background:var(--white); border:1px solid var(--line); border-radius:16px; padding:12px; box-shadow:0 6px 18px rgba(214,188,199,.12); }
	[data-testid="stMetricLabel"] { font:500 11px 'IBM Plex Mono' !important; text-transform:uppercase; }
	[data-testid="stMetricValue"] { font-family:'Space Grotesk' !important; }
	.hint { color:var(--muted) !important; font-size:14px; line-height:1.55; }
	.tag { display:inline-block; background:var(--blue); border:1px solid #b2d2ed; border-radius:9px; padding:4px 8px; margin:3px 3px 3px 0; font:500 11px 'IBM Plex Mono'; }
	.stAlert { border-radius:14px !important; border:1px solid #ecd48c !important; background:var(--yellow) !important; }
	@media (max-width:700px) { .hero { align-items:flex-start; flex-direction:column; } .hero-mark { width:86px; height:86px; font-size:28px; } .section-intro { margin-top:34px; } .stTabs [data-baseweb="tab"] { padding:0 10px; font-size:10px !important; } }
	</style>
	""",
	unsafe_allow_html=True,
)


def init_state():
	st.session_state.setdefault("df_raw", None)
	st.session_state.setdefault("df_clean", None)
	st.session_state.setdefault("history", [])
	st.session_state.setdefault("chat_messages", [])


def csv_bytes(frame):
	return frame.to_csv(index=False).encode("utf-8")


def section_title(number, title):
	st.markdown(f'<div class="section-intro"><h2>{title}</h2><span class="section-number">{number} / DATALAB</span></div>', unsafe_allow_html=True)


def dataset_context(frame):
	if frame is None:
		return "No hay un dataset cargado en esta sesión. No existe todavía una variable DataFrame utilizable."

	columns = ", ".join(f"{column} ({dtype})" for column, dtype in frame.dtypes.items())
	numeric = frame.select_dtypes(include="number")
	if numeric.empty:
		stats = "No hay columnas numéricas."
	else:
		stats = numeric.describe().round(3).to_string()
	return f"Variable DataFrame: df\nFilas: {len(frame)}\nColumnas: {columns}\nValores nulos: {int(frame.isna().sum().sum())}\nResumen numérico:\n{stats}"


def extract_python_code(answer):
	match = re.search(r"```(?:python|py)?\s*\n?(.*?)```", answer, re.IGNORECASE | re.DOTALL)
	if match:
		return match.group(1).strip()
	if re.search(r"(?:plt\.|sns\.|pandas\.|df\[|df\.)", answer):
		return answer.strip()
	return None


def validate_generated_code(code):
	try:
		tree = ast.parse(code, mode="exec")
	except SyntaxError as exc:
		raise ValueError(f"El código generado no es válido: {exc.msg}") from exc

	approved_imports = {"joblib", "matplotlib", "numpy", "pandas", "seaborn", "sklearn"}
	blocked_names = {"__import__", "compile", "eval", "exec", "open", "input"}
	for node in ast.walk(tree):
		if isinstance(node, ast.Import):
			modules = [alias.name.split(".")[0] for alias in node.names]
			if any(module not in approved_imports for module in modules):
				raise ValueError("El código solo puede importar librerías de análisis disponibles.")
		if isinstance(node, ast.ImportFrom):
			module = (node.module or "").split(".")[0]
			if module not in approved_imports:
				raise ValueError("El código solo puede importar librerías de análisis disponibles.")
		if isinstance(node, ast.Name) and (node.id in blocked_names or node.id.startswith("__")):
			raise ValueError("El código generado contiene una operación no permitida.")
		if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
			raise ValueError("El código generado contiene una operación no permitida.")


def execute_generated_code(code, frame):
	validate_generated_code(code)
	plt.close("all")
	approved_imports = {"joblib", "matplotlib", "numpy", "pandas", "seaborn", "sklearn"}

	def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
		if name.split(".")[0] not in approved_imports:
			raise ImportError(f"Import no permitido: {name}")
		return builtins.__import__(name, globals, locals, fromlist, level)

	allowed_builtins = {
		"abs": abs,
		"enumerate": enumerate,
		"__import__": safe_import,
		"len": len,
		"max": max,
		"min": min,
		"range": range,
		"round": round,
		"sorted": sorted,
		"sum": sum,
		"zip": zip,
	}
	execution_globals = {
		"__builtins__": allowed_builtins,
		"df": frame,
		"pandas": pd,
		"plt": plt,
		"sns": sns,
		"np": np,
		"joblib": joblib,
	}
	output = io.StringIO()
	tree = ast.parse(code, mode="exec")
	result = None
	with contextlib.redirect_stdout(output):
		if tree.body and isinstance(tree.body[-1], ast.Expr):
			last_expression = tree.body.pop().value
			if tree.body:
				exec(compile(ast.fix_missing_locations(tree), "<codigo-generado>", "exec"), execution_globals)
			result = eval(compile(ast.Expression(last_expression), "<codigo-generado>", "eval"), execution_globals)
		else:
			exec(compile(tree, "<codigo-generado>", "exec"), execution_globals)
	return {
		"figures": list(plt.get_fignums()),
		"result": result,
		"output": output.getvalue().strip(),
	}


def render_assistant_message(content, frame):
	code = extract_python_code(content)
	if not code:
		st.markdown(content)
		return
	st.code(code, language="python")
	try:
		execution = execute_generated_code(code, frame)
		if execution["output"]:
			st.code(execution["output"])
		if execution["result"] is not None:
			result = execution["result"]
			if isinstance(result, pd.DataFrame):
				st.dataframe(result, use_container_width=True)
			elif isinstance(result, pd.Series):
				st.dataframe(result.to_frame(), use_container_width=True)
			else:
				st.write(result)
		if execution["figures"]:
			st.markdown("#### Resultado")
		for figure_number in execution["figures"]:
			st.pyplot(plt.figure(figure_number), clear_figure=True)
		if not execution["figures"] and execution["result"] is None and not execution["output"]:
			st.info("El código se ejecutó, pero no produjo un resultado visible.")
	except Exception as exc:
		st.error(f"No se pudo ejecutar el código generado: {exc}")


def ask_llama(messages, frame):
	system_prompt = (
		"Actúa como un experto en análisis y visualización de datos utilizando Python.\n\n"
		"Tu objetivo es interpretar la petición del usuario, identificar las variables y "
		"columnas necesarias y generar código Python que pueda ser ejecutado posteriormente "
		"por mi aplicación.\n\n"
		"LIBRERÍAS DISPONIBLES:\n"
		"Las siguientes librerías ya están importadas en el entorno de ejecución: pandas, "
		"numpy como np, matplotlib.pyplot como plt, seaborn como sns y joblib. No debes "
		"importar ninguna. Nunca generes imports de esas librerías ni de plt.\n\n"
		"DATOS:\n"
		"El DataFrame principal se llama df y será proporcionado por el sistema. Utiliza únicamente las "
		"variables y columnas que existan. No inventes nombres de archivos, rutas, DataFrames, "
		"columnas, valores ni datos.\n\n"
		"ANÁLISIS DE LA PETICIÓN:\n"
		"Identifica si se solicita una visualización, una consulta de datos o una operación "
		"de análisis. Identifica las columnas necesarias y verifica que sean adecuadas. Si "
		"falta información indispensable, solicita únicamente ese dato. Si existe toda la "
		"información, genera el código Python. No asumas que toda petición genera una gráfica.\n\n"
		"REGLAS DEL CÓDIGO:\n"
		"El código debe ser Python válido, no contener imports, Markdown ni explicaciones. "
		"No utilices plt.show(); la aplicación mostrará automáticamente las figuras. Utiliza "
		"plt, sns, pandas, np, joblib y df directamente cuando sea necesario. Crea una figura "
		"con plt.figure() cuando corresponda y deja la figura disponible. Para consultas y "
		"operaciones, deja el resultado como última expresión: puede ser un DataFrame, una "
		"Series, una lista, un número o texto. Para df.info(), no añadas explicaciones.\n\n"
		"PARA BOXPLOT:\n"
		"Utiliza las columnas numéricas reales, sns.boxplot, un título, etiquetas apropiadas "
		"y plt.tight_layout(), sin plt.show().\n\n"
		"FORMATO DE RESPUESTA:\n"
		"Si tienes toda la información, devuelve únicamente código Python sin bloque Markdown. "
		"Si falta información, indica exactamente qué dato necesitas.\n\n"
		"Contexto disponible:\n"
		+ dataset_context(frame)
	)
	payload = {
		"model": "llama3.2",
		"stream": False,
		"messages": [{"role": "system", "content": system_prompt}, *messages],
	}
	ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
	response = requests.post(f"{ollama_url}/api/chat", json=payload, timeout=120)
	response.raise_for_status()
	answer = response.json().get("message", {}).get("content")
	if not answer:
		raise RuntimeError("Ollama devolvió una respuesta vacía.")
	return answer


init_state()

with st.sidebar:
	st.markdown('<div class="eyebrow">DataLab / 01</div>', unsafe_allow_html=True)
	st.markdown("## Cargar dataset")
	uploaded = st.file_uploader("Archivo CSV", type=["csv"], label_visibility="collapsed")
	st.caption("El archivo permanece en esta sesión local.")
	if uploaded is not None:
		try:
			loaded = pd.read_csv(uploaded, low_memory=False)
			if st.session_state["df_raw"] is None or not loaded.equals(st.session_state["df_raw"]):
				st.session_state["df_raw"] = loaded
				st.session_state["df_clean"] = loaded.copy()
				st.session_state["history"] = ["Dataset inicial cargado"]
		except Exception as exc:
			st.error(f"No se pudo leer el CSV: {exc}")
	if st.session_state["df_clean"] is not None:
		frame = st.session_state["df_clean"]
		st.markdown("---")
		st.markdown('<div class="eyebrow">Estado</div>', unsafe_allow_html=True)
		st.write(f"**{len(frame):,}** filas")
		st.write(f"**{len(frame.columns)}** columnas")
		st.write(f"**{int(frame.isna().sum().sum()):,}** nulos")
		if st.button("Restablecer datos", use_container_width=True):
			st.session_state["df_clean"] = st.session_state["df_raw"].copy()
			st.session_state["history"] = ["Dataset restaurado"]
			st.rerun()

st.markdown('<div class="eyebrow">Estudio de datos / versión 1.0</div>', unsafe_allow_html=True)
st.markdown('<div class="hero"><div class="hero-copy"><h1>Datos con<br><span style="color:#d77f9a">criterio.</span></h1><p>Un espacio de trabajo claro para entender, preparar y poner a prueba tus datos sin perder de vista lo importante.</p></div><div class="hero-mark">◈</div></div>', unsafe_allow_html=True)

section_title("IA", "Habla con tus datos")
chat_left, chat_right = st.columns([2.2, 1])
with chat_left:
	for message in st.session_state["chat_messages"]:
		with st.chat_message(message["role"]):
			if message["role"] == "assistant":
				render_assistant_message(message["content"], st.session_state["df_clean"])
			else:
				st.markdown(message["content"])
	if prompt := st.chat_input("Pregunta algo sobre tus datos..."):
		st.session_state["chat_messages"].append({"role": "user", "content": prompt})
		with st.chat_message("user"):
			st.markdown(prompt)
		with st.chat_message("assistant"):
			try:
				with st.spinner("Llama 3.2 está pensando..."):
					answer = ask_llama(st.session_state["chat_messages"], st.session_state["df_clean"])
				render_assistant_message(answer, st.session_state["df_clean"])
				st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
			except requests.exceptions.ConnectionError:
				st.error("No se pudo conectar con Ollama. Inicia Ollama y descarga el modelo con `ollama pull llama3.2`.")
			except requests.exceptions.Timeout:
				st.error("Llama 3.2 tardó demasiado en responder. Comprueba que Ollama esté activo y vuelve a intentarlo.")
			except requests.exceptions.HTTPError as exc:
				st.error(f"Ollama rechazó la petición: {exc}. Comprueba que exista el modelo `llama3.2`.")
			except (ValueError, RuntimeError) as exc:
				st.error(f"No se pudo leer la respuesta de Llama 3.2: {exc}")
with chat_right:
		st.markdown('<div class="panel panel-mint"><h3>Llama 3.2</h3><p class="hint">Asistente local para explorar el dataset, interpretar métricas y proponer próximos análisis.</p></div>', unsafe_allow_html=True)
		st.caption("Necesita Ollama ejecutándose en este equipo.")
		if st.button("Limpiar conversación", use_container_width=True):
			st.session_state["chat_messages"] = []
			st.rerun()

if st.session_state["df_clean"] is None:
	section_title("00", "Empieza por una tabla")
	st.markdown('<div class="panel panel-accent"><h3>Tu mesa de trabajo está lista.</h3><p class="hint">Carga un archivo CSV desde la barra lateral para explorar su estructura, detectar valores vacíos y construir un primer modelo.</p></div>', unsafe_allow_html=True)
else:
	df = st.session_state["df_clean"]
	section_title("01", "Panorama")
	c1, c2, c3, c4 = st.columns(4)
	for col, label, value in [(c1, "Filas", f"{len(df):,}"), (c2, "Columnas", f"{len(df.columns)}"), (c3, "Nulos", f"{int(df.isna().sum().sum()):,}"), (c4, "Memoria", f"{df.memory_usage(deep=True).sum()/1024:.1f} KB")]:
		with col:
			st.markdown(f'<div class="stat"><span class="stat-label">{label}</span><span class="stat-value">{value}</span></div>', unsafe_allow_html=True)

	tab_explore, tab_clean, tab_model = st.tabs(["Explorar", "Preparar", "Modelar"])
	with tab_explore:
		st.markdown("### Lectura rápida")
		left, right = st.columns([1.05, 1.95])
		with left:
			st.markdown('<div class="panel panel-blue"><h3>Composición</h3><p class="hint">Tipos de columna y volumen de valores ausentes.</p></div>', unsafe_allow_html=True)
			overview = pd.DataFrame({"Tipo": df.dtypes.astype(str), "Nulos": df.isna().sum(), "% nulos": (df.isna().mean()*100).round(1)})
			st.dataframe(overview, use_container_width=True, height=300)
		with right:
			st.markdown('<div class="panel panel-mint"><h3>Relación entre variables</h3><p class="hint">Elige dos variables numéricas para encontrar patrones.</p></div>', unsafe_allow_html=True)
			numeric = df.select_dtypes(include="number").columns.tolist()
			if len(numeric) >= 2:
				x_col, y_col = st.columns(2)
				x = x_col.selectbox("Eje X", numeric, key="explore_x")
				y = y_col.selectbox("Eje Y", numeric, index=1, key="explore_y")
				fig, ax = plt.subplots(figsize=(8, 3.8))
				sns.scatterplot(data=df, x=x, y=y, color="#d77f9a", edgecolor="#e4b9c8", linewidth=.5, ax=ax)
				ax.grid(alpha=.18); ax.set_facecolor("#fffdf8"); fig.patch.set_facecolor("#fffdf8"); fig.tight_layout()
				st.pyplot(fig, clear_figure=True)
			else:
				st.info("Necesitas al menos dos columnas numéricas para dibujar esta relación.")
		st.markdown("### Muestra de datos")
		st.dataframe(df.head(20), use_container_width=True)

	with tab_clean:
		section_title("02", "Preparar")
		a, b = st.columns(2)
		with a:
			st.markdown('<div class="panel panel-yellow"><h3>Completar nulos</h3><p class="hint">Media para números y moda para categorías.</p></div>', unsafe_allow_html=True)
			if st.button("Aplicar imputación", use_container_width=True):
				for column in df.select_dtypes(include="number"):
					if df[column].isna().any(): st.session_state["df_clean"][column] = df[column].fillna(df[column].mean())
				for column in df.select_dtypes(exclude="number"):
					if df[column].isna().any():
						mode = df[column].mode()
						st.session_state["df_clean"][column] = df[column].fillna(mode.iloc[0] if not mode.empty else "Desconocido")
				st.session_state["history"].append("Imputación automática")
				st.rerun()
		with b:
			st.markdown('<div class="panel panel-blue"><h3>Eliminar columnas</h3><p class="hint">Retira variables que no necesitas para el análisis.</p></div>', unsafe_allow_html=True)
			remove = st.multiselect("Columnas", df.columns.tolist(), key="remove_columns")
			if st.button("Eliminar seleccionadas", use_container_width=True):
				if remove:
					st.session_state["df_clean"] = df.drop(columns=remove)
					st.session_state["history"].append(f"Columnas eliminadas: {', '.join(remove)}")
					st.rerun()
				st.warning("Selecciona al menos una columna.")
		st.markdown("### Operaciones recientes")
		st.markdown("<br>".join(f'<span class="tag">{item}</span>' for item in st.session_state["history"]), unsafe_allow_html=True)
		st.download_button("Descargar CSV preparado", csv_bytes(df), "dataset_preparado.csv", "text/csv")

	with tab_model:
		section_title("03", "Modelar")
		numeric = df.select_dtypes(include="number").columns.tolist()
		if len(numeric) < 2:
			st.info("Necesitas al menos dos columnas numéricas para iniciar un modelo.")
		else:
			mode = st.radio("Tipo de modelo", ["Predicción", "Agrupamiento"], horizontal=True)
			if mode == "Predicción":
				target = st.selectbox("Variable objetivo", df.columns, key="target")
				features = st.multiselect("Variables predictoras", [c for c in df.columns if c != target], default=[c for c in numeric if c != target], key="features")
				algorithm = st.selectbox("Algoritmo", ["Regresión lineal", "Regresión logística"])
				if st.button("Entrenar modelo", use_container_width=True):
					try:
						clean = df[features + [target]].dropna()
						X, y = clean[features], clean[target]
						if X.select_dtypes(exclude="number").shape[1] or not features: raise ValueError("Usa al menos una variable predictora numérica.")
						X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
						if algorithm == "Regresión lineal":
							model = LinearRegression().fit(X_train, y_train); pred = model.predict(X_test)
							m1, m2, m3 = st.columns(3); m1.metric("R²", f"{r2_score(y_test, pred):.3f}"); m2.metric("MAE", f"{mean_absolute_error(y_test, pred):.3f}"); m3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, pred)):.3f}")
						else:
							model = LogisticRegression(max_iter=1000).fit(X_train, y_train); pred = model.predict(X_test)
							m1, m2 = st.columns(2); m1.metric("Exactitud", f"{accuracy_score(y_test, pred):.3f}"); m2.metric("F1", f"{f1_score(y_test, pred, average='weighted', zero_division=0):.3f}")
					except Exception as exc: st.error(f"No se pudo entrenar: {exc}")
			else:
				selected = st.multiselect("Variables para agrupar", numeric, default=numeric[:min(3, len(numeric))], key="cluster_features")
				clusters = st.slider("Cantidad de grupos", 2, 8, 3)
				if st.button("Ejecutar K-Means", use_container_width=True):
					try:
						data = df[selected].dropna(); scaled = StandardScaler().fit_transform(data); labels = KMeans(n_clusters=clusters, n_init=10, random_state=42).fit_predict(scaled)
						m1, m2 = st.columns(2); m1.metric("Silhouette", f"{silhouette_score(scaled, labels):.3f}"); m2.metric("Grupos", clusters)
						pca = PCA(n_components=2).fit_transform(scaled); fig, ax = plt.subplots(figsize=(8, 4)); sns.scatterplot(x=pca[:, 0], y=pca[:, 1], hue=labels, palette=["#d77f9a", "#8dbde5", "#9acdb9", "#e9c978"], ax=ax, legend=False); ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2"); fig.tight_layout(); st.pyplot(fig, clear_figure=True)
					except Exception as exc: st.error(f"No se pudo agrupar: {exc}")

st.markdown('<div style="border-top:1px solid #eadde2;margin-top:64px;padding-top:14px;font:500 11px IBM Plex Mono;color:#8993a2">DATALAB / EXPLORAR ES UNA FORMA DE PENSAR</div>', unsafe_allow_html=True)
