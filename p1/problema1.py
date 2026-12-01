# TP2 - Problema 1: Detección y clasificación de monedas y dados
#   A. Segmentar monedas y dados de forma automática
#   B. Clasificar los tipos de moneda y contarlas
#   C. Leer el valor de la cara superior de cada dado y contarlos
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

CARPETA = os.path.dirname(os.path.abspath(__file__))
RUTA_IMAGEN = os.path.join(CARPETA, '..', 'info', 'img', 'monedas.jpg')
CARPETA_FIGURAS = os.path.join(CARPETA, 'informe_figuras')
os.makedirs(CARPETA_FIGURAS, exist_ok=True)

# Todos los UMBRALES se calculan solos sobre la imagen (Otsu o el método iterativo de la teoría, U3).
# Los únicos números fijos son tamaños de ventanas y de elementos estructurales, elegidos a partir del
# tamaño de los objetos (a media resolución una moneda mide entre ~135 y ~185 px de diámetro y un punto
# del dado ~25 px):
ESCALA = 0.5            # se trabaja a media resolución (la imagen original es de 3872x2680)
REDUCCION_FONDO = 8     # el fondo se estima sobre la imagen reducida 8 veces (ahí una moneda mide ~17-23 px)
VENTANA_MEDIANA = 41    # ~2 veces la moneda más grande en la imagen reducida: en cada ventana hay más fondo
                        # que moneda, entonces la mediana devuelve el valor del fondo
K_MASCARA = 21          # cierre y apertura de la máscara: tapa los cortes del borde y borra ruido; es mucho
                        # menor que una moneda, así que no la deforma
K_PUNTOS = 9            # apertura dentro del dado: borra manchitas de ruido y deja los puntos (~25 px). Con 7
                        # sobrevivía una mancha redonda junto al dado 2 y se contaba como un punto más
CANT_TIPOS_MONEDA = 3   # 10 centavos, 1 peso y 50 centavos


def mostrar(imagenes, titulos, titulo_figura, archivo=None):
    """Muestra varias imágenes una al lado de la otra (en gris si tienen 2 dimensiones)."""
    plt.figure(figsize=(6 * len(imagenes), 5))
    for i, (im, titulo) in enumerate(zip(imagenes, titulos)):
        plt.subplot(1, len(imagenes), i + 1)
        if im.ndim == 2:
            plt.imshow(im, cmap='gray')
        else:
            plt.imshow(im)
        plt.title(titulo)
        plt.axis('off')
    plt.suptitle(titulo_figura)
    plt.tight_layout()
    if archivo:
        plt.savefig(os.path.join(CARPETA_FIGURAS, archivo), dpi=110, bbox_inches='tight')
    plt.show()


def rellenar_huecos(img):
    """Relleno de huecos con floodFill (versión 2 de la U6): se inunda el fondo desde la esquina,
    el complemento son los huecos y se los suma a la imagen."""
    inundada = img.copy()
    alto, ancho = img.shape
    mascara = np.zeros((alto + 2, ancho + 2), np.uint8)
    cv2.floodFill(inundada, mascara, (0, 0), 255)
    return img | cv2.bitwise_not(inundada)


def umbral_iterativo(valores, tolerancia):
    """Selección automática de umbral de la teoría (U3, umbralado global):
    1) T inicial = promedio, 2) se separa en 2 grupos, 3) T = promedio de las medias de los grupos,
    4) se repite hasta que T casi no cambia."""
    valores = np.asarray(valores, dtype=float)
    T = valores.mean()
    while True:
        T_nuevo = 0.5 * (valores[valores >= T].mean() + valores[valores < T].mean())
        if abs(T - T_nuevo) < tolerancia:
            return T_nuevo
        T = T_nuevo


def factor_forma(contorno):
    """rho = 4*pi*A / P^2 (U7 compacidad / clasifico_celulas): 1 para un círculo, pi/4 = 0,785 para un cuadrado."""
    area = cv2.contourArea(contorno)
    perimetro = cv2.arcLength(contorno, True)
    return 4 * np.pi * area / perimetro ** 2


# =============================================================================
# A. SEGMENTACIÓN
# =============================================================================
print('=' * 60)
print('A. SEGMENTACIÓN')
print('=' * 60)

img = cv2.imread(RUTA_IMAGEN)
if img is None:
    raise FileNotFoundError(f"No se encontró la imagen {RUTA_IMAGEN}")
img = cv2.resize(img, None, fx=ESCALA, fy=ESCALA)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
alto, ancho = gris.shape
print(f"[A1] Imagen de trabajo: {ancho}x{alto} px")

# --- A1. ¿Alcanza con un umbral global? --------------------------------------
# Se prueba Otsu sobre la imagen en grises: como el fondo va de oscuro (izquierda) a claro (derecha),
# el umbral global se queda con media imagen de fondo y no separa las monedas.
t_global, bw_global = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"[A1] Otsu global sobre grises = {t_global:.0f} -> no sirve (fondo no uniforme)")
plt.figure(figsize=(18, 5))
plt.subplot(131); plt.imshow(img_rgb); plt.title('Original'); plt.axis('off')
plt.subplot(132); plt.hist(gris.ravel(), bins=256, range=[0, 256]); plt.axvline(t_global, color='r')
plt.title(f'Histograma de grises (Otsu = {t_global:.0f})')
plt.subplot(133); plt.imshow(bw_global, cmap='gray'); plt.title('Umbral global de Otsu'); plt.axis('off')
plt.suptitle('A1. Con un umbral global no se pueden separar los objetos')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_FIGURAS, 'p1_A1_original_histograma.png'), dpi=110, bbox_inches='tight')
plt.show()

# --- A2. Modelo del fondo y diferencia con el fondo ---------------------------
# Es el umbralado local de la teoría (U3): g = 1 si |f(x,y) - fondo(x,y)| >= T0.
# - Top-hat (U6) no sirve acá: solo detecta objetos MÁS CLAROS que el fondo, y a la derecha hay monedas
#   más oscuras que el fondo. Además, en el centro las monedas están tan juntas que el elemento estructural
#   (más grande que una moneda) no entra entre ellas y el fondo queda mal estimado.
# - Por eso el fondo se estima con una MEDIANA grande (U2), que borra los objetos claros y los oscuros,
#   y se usa la diferencia absoluta (cv2.absdiff, como en el top-hat manual de la U6).
# - En grises hay monedas plateadas con casi el mismo brillo que el fondo, así que se hace por canal
#   (B, G y R) y se toma el máximo: un píxel es objeto si difiere del fondo en cualquiera de los 3 canales.
img_chica = cv2.resize(img, None, fx=1 / REDUCCION_FONDO, fy=1 / REDUCCION_FONDO)
fondo_chico = cv2.merge([cv2.medianBlur(canal, VENTANA_MEDIANA) for canal in cv2.split(img_chica)])
fondo = cv2.resize(fondo_chico, (ancho, alto))
diferencia = cv2.absdiff(img, fondo).max(axis=2)
mostrar([cv2.cvtColor(fondo, cv2.COLOR_BGR2RGB), diferencia],
        ['Fondo estimado (mediana)', 'Diferencia con el fondo (máximo de los 3 canales)'],
        'A2. Corrección del fondo no uniforme', 'p1_A2_fondo_corregido.png')

# --- A3. Umbral de Otsu sobre la diferencia ------------------------------------
t_otsu, mascara = cv2.threshold(diferencia, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"[A3] Umbral de Otsu sobre la diferencia = {t_otsu:.0f}")
mostrar([mascara], [f'Otsu = {t_otsu:.0f}'], 'A3. Máscara binaria', 'p1_A3_mascara.png')

# --- A4. Morfología: cierre + relleno de huecos + apertura -------------------
# El interior de las monedas (relieve) y algunos bordes quedan incompletos: el cierre une los cortes del
# borde, el relleno completa el interior y la apertura borra el ruido y suaviza el contorno.
ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_MASCARA, K_MASCARA))
cerrada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, ee)
rellena = rellenar_huecos(cerrada)
limpia = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, ee)
mostrar([cerrada, rellena, limpia], ['Cierre', 'Relleno de huecos', 'Apertura'],
        'A4. Morfología', 'p1_A4_morfologia.png')

# --- A5. Componentes conectadas ------------------------------------------------
num_objetos, etiquetas, stats, centroides = cv2.connectedComponentsWithStats(limpia, connectivity=8, ltype=cv2.CV_32S)
print(f"[A5] Objetos encontrados: {num_objetos - 1}")
etiquetas_color = cv2.applyColorMap(np.uint8(255 / (num_objetos - 1) * etiquetas), cv2.COLORMAP_JET)
etiquetas_color[etiquetas == 0] = 0
mostrar([cv2.cvtColor(etiquetas_color, cv2.COLOR_BGR2RGB)], [f'{num_objetos - 1} objetos'],
        'A5. Componentes conectadas', 'p1_A5_etiquetas.png')

# --- A6. Monedas vs dados con el factor de forma -------------------------------
# rho = 4*pi*A/P^2: círculo = 1, cuadrado = 0,785. El umbral entre los dos grupos se calcula con el
# método iterativo de la teoría aplicado a los valores de rho (no se fija a mano).
objetos = []
for i in range(1, num_objetos):
    objeto = (etiquetas == i).astype(np.uint8)
    contornos, _ = cv2.findContours(objeto, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    objetos.append({'id': i, 'contorno': contornos[0], 'area': stats[i, cv2.CC_STAT_AREA],
                    'rho': factor_forma(contornos[0]), 'centro': centroides[i]})

umbral_rho = umbral_iterativo([o['rho'] for o in objetos], 0.001)
monedas = [o for o in objetos if o['rho'] >= umbral_rho]
dados = [o for o in objetos if o['rho'] < umbral_rho]

print(f"[A6] Umbral automático de rho = {umbral_rho:.3f}")
print("      id   área    rho   tipo")
for o in objetos:
    print(f"      {o['id']:2d}  {o['area']:6d}  {o['rho']:.3f}  {'moneda' if o['rho'] >= umbral_rho else 'dado'}")
print(f"[A6] Monedas: {len(monedas)} | Dados: {len(dados)}")

vis = img_rgb.copy()
cv2.drawContours(vis, [o['contorno'] for o in monedas], -1, (0, 200, 0), 4)
cv2.drawContours(vis, [o['contorno'] for o in dados], -1, (255, 0, 0), 4)
mostrar([vis], [f'Monedas (verde): {len(monedas)} | Dados (rojo): {len(dados)}'],
        f'A6. Separación por factor de forma (umbral rho = {umbral_rho:.3f})', 'p1_A6_monedas_vs_dados.png')

# =============================================================================
# B. CLASIFICACIÓN DE MONEDAS
# =============================================================================
print('=' * 60)
print('B. CLASIFICACIÓN DE MONEDAS')
print('=' * 60)

# Los 3 tipos tienen tamaños distintos, así que alcanza con el área. Se agrupan con k-means (U5) en 3 grupos
# y cada grupo se nombra por su tamaño: la más chica es la de 10 centavos, la mediana la de 1 peso y la
# más grande la de 50 centavos. Las dos monedas plateadas de 10 centavos (con el "10" y con la cara)
# tienen el mismo tamaño y quedan en el mismo grupo.
areas = np.float32([o['area'] for o in monedas]).reshape(-1, 1)
criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
_, grupo, centros = cv2.kmeans(areas, CANT_TIPOS_MONEDA, None, criterio, 10, cv2.KMEANS_RANDOM_CENTERS)

orden = np.argsort(centros.ravel())          # grupos de menor a mayor área
nombres = {orden[0]: '10 centavos', orden[1]: '1 peso', orden[2]: '50 centavos'}
valores = {'10 centavos': 0.10, '1 peso': 1.00, '50 centavos': 0.50}
colores = {'10 centavos': (0, 120, 255), '1 peso': (220, 0, 220), '50 centavos': (255, 200, 0)}
for o, g in zip(monedas, grupo.ravel()):
    o['tipo'] = nombres[g]

for g in orden:
    print(f"[B] Grupo {nombres[g]:12s}: área media = {centros[g, 0]:.0f} px")

conteo = {nombre: sum(o['tipo'] == nombre for o in monedas) for nombre in ['10 centavos', '1 peso', '50 centavos']}
total = sum(conteo[nombre] * valores[nombre] for nombre in conteo)
print("[B] Conteo de monedas:")
for nombre, cantidad in conteo.items():
    print(f"      {nombre:12s}: {cantidad}")
print(f"      Total: {len(monedas)} monedas, ${total:.2f}")

vis = img_rgb.copy()
for o in monedas:
    cv2.drawContours(vis, [o['contorno']], -1, colores[o['tipo']], 5)
    x, y = int(o['centro'][0]), int(o['centro'][1])
    cv2.putText(vis, o['tipo'].replace(' centavos', 'c'), (x - 40, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
mostrar([vis], [' | '.join(f'{n}: {c}' for n, c in conteo.items())],
        'B. Clasificación de monedas', 'p1_B_clasificacion_monedas.png')

# =============================================================================
# C. DADOS
# =============================================================================
print('=' * 60)
print('C. DADOS')
print('=' * 60)

# Dentro de cada dado, los puntos son las zonas oscuras. El umbral se calcula con Otsu usando solo los
# píxeles del dado. Además de los puntos de la cara superior aparecen los de las caras laterales (se ven
# como elipses por la perspectiva) y la sombra: se descartan con el factor de forma, de nuevo con un umbral
# automático (método iterativo) calculado sobre todos los candidatos de los dos dados juntos.
gris_suave = cv2.GaussianBlur(gris, (5, 5), 0)
ee_puntos = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_PUNTOS, K_PUNTOS))
candidatos = []
for j, d in enumerate(dados):
    x, y, w, h = stats[d['id'], :4]
    recorte = gris_suave[y:y + h, x:x + w]
    pixeles_dado = etiquetas[y:y + h, x:x + w] == d['id']
    t_dado, _ = cv2.threshold(recorte[pixeles_dado].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    oscuro = ((recorte < t_dado) & pixeles_dado).astype(np.uint8) * 255
    oscuro = cv2.morphologyEx(oscuro, cv2.MORPH_OPEN, ee_puntos)
    contornos, _ = cv2.findContours(oscuro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    d['caja'], d['oscuro'], d['t_dado'] = (x, y, w, h), oscuro, t_dado
    for c in contornos:
        candidatos.append({'dado': j, 'contorno': c, 'rho': factor_forma(c)})

umbral_puntos = umbral_iterativo([c['rho'] for c in candidatos], 0.001)
print(f"[C] Umbral automático de rho para los puntos = {umbral_puntos:.3f}")

plt.figure(figsize=(15, 5 * len(dados)))
vis = img_rgb.copy()
for j, d in enumerate(dados):
    x, y, w, h = d['caja']
    propios = [c for c in candidatos if c['dado'] == j]
    puntos = [c for c in propios if c['rho'] >= umbral_puntos]
    d['valor'] = len(puntos)
    print(f"[C] Dado {j + 1}: Otsu interno = {d['t_dado']:.0f} | candidatos: {len(propios)} | "
          f"rho = {[round(c['rho'], 2) for c in propios]} -> valor {d['valor']}")

    salida = img_rgb[y:y + h, x:x + w].copy()
    for c in propios:
        color = (0, 255, 0) if c['rho'] >= umbral_puntos else (255, 0, 0)
        cv2.drawContours(salida, [c['contorno']], -1, color, 2)
    plt.subplot(len(dados), 3, 3 * j + 1); plt.imshow(img_rgb[y:y + h, x:x + w]); plt.title(f'Dado {j + 1}'); plt.axis('off')
    plt.subplot(len(dados), 3, 3 * j + 2); plt.imshow(d['oscuro'], cmap='gray'); plt.title(f'Zonas oscuras (Otsu = {d["t_dado"]:.0f})'); plt.axis('off')
    plt.subplot(len(dados), 3, 3 * j + 3); plt.imshow(salida); plt.title(f'Verde = punto -> valor {d["valor"]}'); plt.axis('off')

    cv2.drawContours(vis, [d['contorno']], -1, (255, 0, 0), 5)
    cv2.putText(vis, str(d['valor']), (int(d['centro'][0]) - 25, int(d['centro'][1]) + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 6)
plt.suptitle(f'C. Puntos de cada dado (umbral rho = {umbral_puntos:.3f})')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_FIGURAS, 'p1_C_dados_pips.png'), dpi=110, bbox_inches='tight')
plt.show()

valores_dados = [d['valor'] for d in dados]
print(f"[C] Dados: {len(dados)} | valores: {valores_dados} | suma: {sum(valores_dados)}")
mostrar([vis], [f'Valores: {valores_dados}'], 'C. Valor de cada dado', 'p1_C_valores_sobre_imagen.png')

print('=' * 60)
print('RESUMEN: ' + ', '.join(f'{c} x {n}' for n, c in conteo.items()) + f' | dados: {valores_dados}')
