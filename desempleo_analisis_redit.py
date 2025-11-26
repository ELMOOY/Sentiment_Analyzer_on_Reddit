import pandas as pd
import praw # Se usa PRAW para la API oficial de Reddit
import time
import re
from collections import Counter
from pysentimiento import create_analyzer
            
REDDIT_CLIENT_ID = "CwZfd7dCM6ciaMTJmSlIJg"
REDDIT_CLIENT_SECRET = "wB6XKdrYV7t-Nxfv0sxkISdJq15Orw"
REDDIT_USER_AGENT = "python:analisis_desempleo_buap:v1.0 (by /u/Clear_Register2636)"

SUBREDDITS_A_BUSCAR = [
    "mexico",             
    "PreguntaReddit",     
    "CDMX",               
    "Guadalajara",
    "Monterrey",
    "Desahogo",           
    "Puebla",          
    "cuentaleareddit"    
]

TERMINOS_DE_BUSQUEDA = [
    "secuelas covid",
    "long covid",
    "covid largo",
    "covid persistente",
    "síndrome post covid",
    
    "no me recupero de covid",
    "sigo con síntomas covid",
    "doctor para long covid",
    "médico secuelas",
    "clínica post covid",
    "tratamiento post covid",
    "ayuda secuelas",

    "niebla mental",
    "fatiga crónica",       
    "cansancio post covid",
    "me canso mucho",
    "me agito al caminar",
    "disnea",                 
    "taquicardia post covid",
    "palpitaciones covid",
    "parosmia",               
    "anosmia",               
    "pérdida de olfato",
    "pérdida de gusto",
    "sabor metálico",
    
    "ansiedad post covid",
    "depresión post covid"
]

LIMITE_POSTS_POR_BUSQUEDA = 25

ARCHIVO_RESULTADOS_GENERALES = 'resultados_sentimiento_reddit.csv'
ARCHIVO_PALABRAS_POSITIVAS = 'diccionario_palabras_positivas_reddit.csv'
ARCHIVO_PALABRAS_NEGATIVAS = 'diccionario_palabras_negativas_reddit.csv'
ARCHIVO_REPORTE_FINAL = 'reporte_final_reddit.txt'

STOPWORDS = set([
    'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las', 'por', 'un',
    'para', 'con', 'no', 'una', 'su', 'al', 'lo', 'como', 'más', 'pero', 'sus',
    'le', 'ya', 'o', 'este', 'ha', 'me', 'si', 'sin', 'sobre', 'este', 'entre',
    'cuando', 'también', 'era', 'fue', 'muy', 'hasta', 'desde', 'yo', 'hay', 'mi',
    'es', 'estoy', 'está', 'porque', 'qué', 'https', 'www', 'com', 'http'
])


def descargar_datos_reddit():
    print("--- INICIANDO FASE 1: DESCARGA DE DATOS DESDE REDDIT ---")
    
    if "AQUÍ_VA_TU" in REDDIT_CLIENT_ID or "AQUÍ_VA_TU" in REDDIT_CLIENT_SECRET:
        print("\n[ERROR FATAL] Las credenciales de Reddit no han sido configuradas.")
        print("Por favor, obtén tus credenciales y pégalas en el script.")
        return None

    try:
        reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT,
        )
        print("Conexión con la API de Reddit exitosa.")
    except Exception as e:
        print(f"\n[ERROR FATAL] No se pudo conectar a Reddit. Revisa tus credenciales. Error: {e}")
        return None

    todos_los_textos = []
    for subreddit_name in SUBREDDITS_A_BUSCAR:
        for termino in TERMINOS_DE_BUSQUEDA:
            print(f"\nBuscando en 'r/{subreddit_name}' el término: '{termino}'...")
            try:
                subreddit = reddit.subreddit(subreddit_name)
                # Usamos search para buscar posts con el término clave.
                search_results = subreddit.search(termino, limit=LIMITE_POSTS_POR_BUSQUEDA)
                
                count = 0
                for submission in search_results:
                    # Agregamos el título y el cuerpo del post
                    if submission.title:
                        todos_los_textos.append([f"r/{subreddit_name}", "Post (Título)", submission.title, termino])
                    if submission.selftext:
                        todos_los_textos.append([f"r/{subreddit_name}", "Post (Cuerpo)", submission.selftext, termino])
                    
                    # Ahora, extraemos los comentarios del post
                    submission.comments.replace_more(limit=0)
                    for comment in submission.comments.list():
                        if comment.body:
                            todos_los_textos.append([f"r/{subreddit_name}", "Comentario", comment.body, termino])
                    count += 1
                
                print(f"Se procesaron {count} posts (y sus comentarios).")

            except Exception as e:
                print(f"¡Error! Ocurrió un problema durante la búsqueda: {e}")
            
            time.sleep(2)  # Pequeña pausa para respetar límites de la API

    if not todos_los_textos:
        return None

    columnas = ['Subreddit', 'Tipo', 'Contenido', 'Término de Búsqueda']
    return pd.DataFrame(todos_los_textos, columns=columnas)

def limpiar_texto(texto):
    if not isinstance(texto, str):
        return []
    texto = texto.lower()
    texto = re.sub(r'https?://\S+', '', texto)
    texto = re.sub(r'u/[a-zA-Z0-9_-]+', '', texto) # Elimina usuarios de Reddit
    texto = re.sub(r'r/[a-zA-Z0-9_]+', '', texto) # Elimina subreddits
    texto = re.sub(r'#', '', texto)
    palabras = re.findall(r'\b[a-záéíóúüñ]+\b', texto)
    return [palabra for palabra in palabras if palabra not in STOPWORDS and len(palabra) > 2]

def analizar_y_generar_reportes(df_datos):
    print("\n--- INICIANDO FASE 2: ANÁLISIS DE SENTIMIENTOS Y REPORTES ---")

    try:
        print("Cargando modelo de análisis de sentimientos...")
        analyzer = create_analyzer(task="sentiment", lang="es")
    except Exception as e:
        print(f"Error fatal: No se pudo inicializar el analizador de sentimientos: {e}")
        return

    print("Analizando sentimientos...")
    df_datos.dropna(subset=['Contenido'], inplace=True)
    resultados = analyzer.predict(df_datos['Contenido'].tolist())
    df_datos['Sentimiento'] = [res.output for res in resultados]

    df_datos.to_csv(ARCHIVO_RESULTADOS_GENERALES, index=False, encoding='utf-8-sig')
    print(f"\n[ÉXITO] Resultados generales guardados en '{ARCHIVO_RESULTADOS_GENERALES}'")

    print("Creando diccionarios de palabras...")
    df_positivos = df_datos[df_datos['Sentimiento'] == 'POS']
    df_negativos = df_datos[df_datos['Sentimiento'] == 'NEG']

    if not df_positivos.empty:
        palabras_positivas = df_positivos['Contenido'].apply(limpiar_texto).sum()
        conteo_positivas = Counter(palabras_positivas)
    else:
        conteo_positivas = Counter()

    if not df_negativos.empty:
        palabras_negativas = df_negativos['Contenido'].apply(limpiar_texto).sum()
        conteo_negativas = Counter(palabras_negativas)
    else:
        conteo_negativas = Counter()

    df_conteo_pos = pd.DataFrame(conteo_positivas.most_common(), columns=['Palabra', 'Frecuencia'])
    df_conteo_pos.to_csv(ARCHIVO_PALABRAS_POSITIVAS, index=False, encoding='utf-8-sig')
    print(f"[ÉXITO] Diccionario positivo guardado en '{ARCHIVO_PALABRAS_POSITIVAS}'")
    
    df_conteo_neg = pd.DataFrame(conteo_negativas.most_common(), columns=['Palabra', 'Frecuencia'])
    df_conteo_neg.to_csv(ARCHIVO_PALABRAS_NEGATIVAS, index=False, encoding='utf-8-sig')
    print(f"[ÉXITO] Diccionario negativo guardado en '{ARCHIVO_PALABRAS_NEGATIVAS}'")

    print("Generando reporte final en texto...")
    total_textos = len(df_datos)
    num_positivos = len(df_positivos)
    num_negativos = len(df_negativos)
    num_neutrales = total_textos - num_positivos - num_negativos

    with open(ARCHIVO_REPORTE_FINAL, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("REPORTE DE ANÁLISIS DE SENTIMIENTOS SOBRE DESEMPLEO (DATOS DE REDDIT)\n")
        f.write("="*60 + "\n\n")
        if total_textos > 0:
            f.write(f"Total de Textos Analizados: {total_textos}\n")
            f.write(f"  - Positivos: {num_positivos} ({num_positivos/total_textos:.2%})\n")
            f.write(f"  - Negativos: {num_negativos} ({num_negativos/total_textos:.2%})\n")
            f.write(f"  - Neutrales: {num_neutrales} ({num_neutrales/total_textos:.2%})\n\n")
        f.write("-" * 20 + " TOP 20 PALABRAS (NEGATIVAS) " + "-"*20 + "\n")
        for palabra, frec in conteo_negativas.most_common(20):
            f.write(f"  - {palabra}: {frec}\n")
        f.write("\n" + "-" * 20 + " TOP 20 PALABRAS (POSITIVAS) " + "-"*20 + "\n")
        for palabra, frec in conteo_positivas.most_common(20):
            f.write(f"  - {palabra}: {frec}\n")
    
    print(f"[ÉXITO] Reporte final guardado en '{ARCHIVO_REPORTE_FINAL}'")


if __name__ == "__main__":
    df_todos_los_datos = descargar_datos_reddit()
    
    if df_todos_los_datos is not None and not df_todos_los_datos.empty:
        print(f"\nDescarga finalizada. Se encontraron un total de {len(df_todos_los_datos)} textos (posts y comentarios).")
        analizar_y_generar_reportes(df_todos_los_datos)
        print("\n¡Proceso completado! Revisa los archivos generados en la carpeta.")
    else:
        print("\nNo se descargaron datos. El programa ha finalizado.")
        print("Posibles causas: no hay posts recientes para los términos de búsqueda o las credenciales son incorrectas.")
