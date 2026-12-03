# TP2 - Problema 1: monedas y dados
# A. Segmentar las monedas y los dados
# B. Clasificar las monedas y contarlas
# C. Leer el valor de cada dado
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

CARPETA = os.path.dirname(os.path.abspath(__file__))
RUTA_IMAGEN = os.path.join(CARPETA, '..', 'info', 'img', 'monedas.jpg')
CARPETA_FIGURAS = os.path.join(CARPETA, 'informe_figuras')
os.makedirs(CARPETA_FIGURAS, exist_ok=True)

# Los umbrales se calculan con Otsu o con el método iterativo.
# Estos valores son tamaños de ventanas y elementos estructurales. Los elegimos según el tamaño de los objetos.
ESCALA = 0.5            # trabajamos con la imagen a la mitad
REDUCCION_FONDO = 8     # el fondo se estima en la imagen reducida 8 veces
VENTANA_MEDIANA = 41    # unas dos veces la moneda más grande en la imagen reducida
K_MASCARA = 21          # elemento para la clausura y la apertura de la máscara
K_PUNTOS = 9            # apertura dentro del dado, más chica que un punto
CANT_TIPOS_MONEDA = 3   # 10 centavos, 1 peso y 50 centavos


def mostrar(imagenes, titulos, titulo_figura, archivo=None):
    """Muestra varias imágenes una al lado de la otra y guarda la figura."""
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
    """Rellena los huecos con floodFill desde la esquina."""
    inundada = img.copy()
    alto, ancho = img.shape
    mascara = np.zeros((alto + 2, ancho + 2), np.uint8)
    cv2.floodFill(inundada, mascara, (0, 0), 255)
    return img | cv2.bitwise_not(inundada)


def umbral_iterativo(valores, tolerancia):
    """Método iterativo: empieza con el promedio y repite hasta que el umbral casi no cambia."""
    valores = np.asarray(valores, dtype=float)
    T = valores.mean()
    while True:
        T_nuevo = 0.5 * (valores[valores >= T].mean() + valores[valores < T].mean())
        if abs(T - T_nuevo) < tolerancia:
            return T_nuevo
        T = T_nuevo


def factor_forma(contorno):
    """rho = 4*pi*A/P^2. Da 1 para un círculo y 0,785 para un cuadrado."""
    area = cv2.contourArea(contorno)
    perimetro = cv2.arcLength(contorno, True)
    return 4 * np.pi * area / perimetro ** 2


# A. Segmentación
print('A. SEGMENTACIÓN')

img = cv2.imread(RUTA_IMAGEN)
if img is None:
    raise FileNotFoundError(f"No se encontró la imagen {RUTA_IMAGEN}")
img = cv2.resize(img, None, fx=ESCALA, fy=ESCALA)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
alto, ancho = gris.shape
print(f"Tamaño de la imagen: {ancho}x{alto}")

# A1. Probamos Otsu sobre toda la imagen. No sirve porque el fondo no es uniforme.
t_global, bw_global = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"A1. Otsu global: {t_global:.0f}. No sirve porque el fondo no es uniforme.")
plt.figure(figsize=(18, 5))
plt.subplot(131); plt.imshow(img_rgb); plt.title('Original'); plt.axis('off')
plt.subplot(132); plt.hist(gris.ravel(), bins=256, range=[0, 256]); plt.axvline(t_global, color='r')
plt.title(f'Histograma (Otsu = {t_global:.0f})')
plt.subplot(133); plt.imshow(bw_global, cmap='gray'); plt.title('Resultado con Otsu global'); plt.axis('off')
plt.suptitle('A1. Umbral global de Otsu')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_FIGURAS, 'p1_A1_original_histograma.png'), dpi=110, bbox_inches='tight')
plt.show()

# A2. Estimamos el fondo con una mediana grande en cada canal y restamos.
# Nos quedamos con el máximo de los 3 canales porque algunas monedas plateadas se parecen al fondo en grises.
img_chica = cv2.resize(img, None, fx=1 / REDUCCION_FONDO, fy=1 / REDUCCION_FONDO)
fondo_chico = cv2.merge([cv2.medianBlur(canal, VENTANA_MEDIANA) for canal in cv2.split(img_chica)])
fondo = cv2.resize(fondo_chico, (ancho, alto))
diferencia = cv2.absdiff(img, fondo).max(axis=2)
mostrar([cv2.cvtColor(fondo, cv2.COLOR_BGR2RGB), diferencia],
        ['Fondo estimado', 'Diferencia con el fondo'],
        'A2. Corrección del fondo', 'p1_A2_fondo_corregido.png')

# A3. Otsu sobre la diferencia
t_otsu, mascara = cv2.threshold(diferencia, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"A3. Otsu sobre la diferencia: {t_otsu:.0f}")
mostrar([mascara], [f'Otsu = {t_otsu:.0f}'], 'A3. Máscara binaria', 'p1_A3_mascara.png')

# A4. Clausura, relleno de huecos y apertura
ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_MASCARA, K_MASCARA))
cerrada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, ee)
rellena = rellenar_huecos(cerrada)
limpia = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, ee)
mostrar([cerrada, rellena, limpia], ['Clausura', 'Relleno de huecos', 'Apertura'],
        'A4. Morfología', 'p1_A4_morfologia.png')

# A5. Componentes conectadas
num_objetos, etiquetas, stats, centroides = cv2.connectedComponentsWithStats(limpia, connectivity=8, ltype=cv2.CV_32S)
print(f"A5. Objetos encontrados: {num_objetos - 1}")
etiquetas_color = cv2.applyColorMap(np.uint8(255 / (num_objetos - 1) * etiquetas), cv2.COLORMAP_JET)
etiquetas_color[etiquetas == 0] = 0
mostrar([cv2.cvtColor(etiquetas_color, cv2.COLOR_BGR2RGB)], [f'{num_objetos - 1} objetos'],
        'A5. Componentes conectadas', 'p1_A5_etiquetas.png')

# A6. Separamos monedas y dados con el factor de forma.
# El umbral sale del método iterativo.
objetos = []
for i in range(1, num_objetos):
    objeto = (etiquetas == i).astype(np.uint8)
    contornos, _ = cv2.findContours(objeto, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    objetos.append({'id': i, 'contorno': contornos[0], 'area': stats[i, cv2.CC_STAT_AREA],
                    'rho': factor_forma(contornos[0]), 'centro': centroides[i]})

umbral_rho = umbral_iterativo([o['rho'] for o in objetos], 0.001)
monedas = [o for o in objetos if o['rho'] >= umbral_rho]
dados = [o for o in objetos if o['rho'] < umbral_rho]

print(f"A6. Umbral de rho: {umbral_rho:.3f}")
print("    objeto  área   rho    tipo")
for o in objetos:
    print(f"    {o['id']:2d}  {o['area']:6d}  {o['rho']:.3f}  {'moneda' if o['rho'] >= umbral_rho else 'dado'}")
print(f"A6. Hay {len(monedas)} monedas y {len(dados)} dados.")

vis = img_rgb.copy()
cv2.drawContours(vis, [o['contorno'] for o in monedas], -1, (0, 200, 0), 4)
cv2.drawContours(vis, [o['contorno'] for o in dados], -1, (255, 0, 0), 4)
mostrar([vis], [f'Monedas: {len(monedas)} (verde), dados: {len(dados)} (rojo)'],
        f'A6. Monedas y dados (umbral de rho = {umbral_rho:.3f})', 'p1_A6_monedas_vs_dados.png')

# B. Clasificación de monedas
print()
print('B. CLASIFICACIÓN DE MONEDAS')

# Cada tipo de moneda tiene un tamaño distinto. Agrupamos las áreas con k-means en 3 grupos.
# Después ordenamos los grupos por área: el más chico es 10 centavos, el del medio 1 peso y el más grande 50 centavos.
areas = np.float32([o['area'] for o in monedas]).reshape(-1, 1)
criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
_, grupo, centros = cv2.kmeans(areas, CANT_TIPOS_MONEDA, None, criterio, 10, cv2.KMEANS_RANDOM_CENTERS)

orden = np.argsort(centros.ravel())
nombres = {orden[0]: '10 centavos', orden[1]: '1 peso', orden[2]: '50 centavos'}
colores = {'10 centavos': (0, 120, 255), '1 peso': (220, 0, 220), '50 centavos': (255, 200, 0)}
for o, g in zip(monedas, grupo.ravel()):
    o['tipo'] = nombres[g]

for g in orden:
    print(f"Área media de las monedas de {nombres[g]}: {centros[g, 0]:.0f}")

conteo = {nombre: sum(o['tipo'] == nombre for o in monedas) for nombre in ['10 centavos', '1 peso', '50 centavos']}
print("Cantidad de monedas:")
for nombre, cantidad in conteo.items():
    print(f"    {nombre}: {cantidad}")
print(f"    Total: {len(monedas)}")

vis = img_rgb.copy()
for o in monedas:
    cv2.drawContours(vis, [o['contorno']], -1, colores[o['tipo']], 5)
    x, y = int(o['centro'][0]), int(o['centro'][1])
    cv2.putText(vis, o['tipo'].replace(' centavos', 'c'), (x - 40, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
mostrar([vis], [', '.join(f'{n}: {c}' for n, c in conteo.items())],
        'B. Clasificación de monedas', 'p1_B_clasificacion_monedas.png')

# C. Dados
print()
print('C. DADOS')

# Dentro de cada dado los puntos son las zonas oscuras. Calculamos Otsu solo con los píxeles del dado.
# También aparecen puntos de las caras laterales y la sombra. Los sacamos con el factor de forma.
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
print(f"Umbral de rho para los puntos: {umbral_puntos:.3f}")

plt.figure(figsize=(15, 5 * len(dados)))
vis = img_rgb.copy()
for j, d in enumerate(dados):
    x, y, w, h = d['caja']
    propios = [c for c in candidatos if c['dado'] == j]
    puntos = [c for c in propios if c['rho'] >= umbral_puntos]
    d['valor'] = len(puntos)
    print(f"Dado {j + 1}: Otsu {d['t_dado']:.0f}, {len(propios)} candidatos, "
          f"rho {[round(c['rho'], 2) for c in propios]}. Valor: {d['valor']}")

    salida = img_rgb[y:y + h, x:x + w].copy()
    for c in propios:
        color = (0, 255, 0) if c['rho'] >= umbral_puntos else (255, 0, 0)
        cv2.drawContours(salida, [c['contorno']], -1, color, 2)
    plt.subplot(len(dados), 3, 3 * j + 1); plt.imshow(img_rgb[y:y + h, x:x + w]); plt.title(f'Dado {j + 1}'); plt.axis('off')
    plt.subplot(len(dados), 3, 3 * j + 2); plt.imshow(d['oscuro'], cmap='gray'); plt.title(f'Zonas oscuras (Otsu = {d["t_dado"]:.0f})'); plt.axis('off')
    plt.subplot(len(dados), 3, 3 * j + 3); plt.imshow(salida); plt.title(f'Puntos contados: {d["valor"]}'); plt.axis('off')

    cv2.drawContours(vis, [d['contorno']], -1, (255, 0, 0), 5)
    cv2.putText(vis, str(d['valor']), (int(d['centro'][0]) - 25, int(d['centro'][1]) + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 6)
plt.suptitle(f'C. Puntos de cada dado (umbral de rho = {umbral_puntos:.3f})')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_FIGURAS, 'p1_C_dados_pips.png'), dpi=110, bbox_inches='tight')
plt.show()

valores_dados = [d['valor'] for d in dados]
print(f"Hay {len(dados)} dados. Valores: {', '.join(str(v) for v in valores_dados)}")
mostrar([vis], [f"Valores: {' y '.join(str(v) for v in valores_dados)}"], 'C. Valor de cada dado', 'p1_C_valores_sobre_imagen.png')

print()
print('RESULTADO FINAL')
for nombre, cantidad in conteo.items():
    print(f"Monedas de {nombre}: {cantidad}")
print(f"Valores de los dados: {', '.join(str(v) for v in valores_dados)}")
