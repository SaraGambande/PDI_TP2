# -----------------------------------------------------------------------------
# TP2 PDI 2026 C2 - Problema 1: Deteccion y clasificacion de monedas y dados
#   A. Segmentar monedas y dados automaticamente
#   B. Clasificar los tipos de moneda y contarlas
#   C. Leer la cara superior de cada dado y contarlos
# Stack de la catedra: cv2 + numpy + matplotlib.
# Uso:  python problema1.py          (muestra cada etapa y guarda las figuras en informe_figuras/)
# -----------------------------------------------------------------------------
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_IMG = os.path.join(AQUI, '..', 'info', 'img', 'monedas.jpg')
DIR_FIG = os.path.join(AQUI, 'informe_figuras')
os.makedirs(DIR_FIG, exist_ok=True)

# --- Parametros (nada se ajusta por objeto) ----------------------------------
ESCALA = 0.5            # se trabaja a media resolucion (mas rapido; el area se mide en esa escala)
BG_REDUCCION = 8        # el fondo se estima sobre una version reducida 1/8
BG_MEDIANA = 41         # ventana de la mediana (en la imagen reducida) > diametro de una moneda
AREA_MIN = 3000         # area minima de un objeto (descarta ruido)
UMBRAL_REDONDEZ = 0.85  # area / area del circulo minimo envolvente: moneda >= umbral, dado < umbral
FACTOR_OTSU = 0.7       # Otsu separa el cuerpo de las monedas pero deja abiertos los bordes tenues: se baja el umbral
K_CLASES = 3            # 10 c, 50 c, 1 peso (decision D1: las dos plateadas son la misma clase)
PIP_CIRC_MIN = 0.70     # circularidad minima de un pip (4*pi*A/P^2)
PIP_AREA_REL = (0.004, 0.06)  # area del pip relativa al area del dado


# --- Helpers -----------------------------------------------------------------
def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    """Helper de la catedra para mostrar imagenes."""
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)


def guardar(nombre):
    """Guarda la figura actual para el informe."""
    plt.savefig(os.path.join(DIR_FIG, nombre), dpi=110, bbox_inches='tight')


def contorno_de(mascara):
    cs, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea)


# =============================================================================
# A. SEGMENTACION
# =============================================================================
print('=' * 70)
print('A. SEGMENTACION')
print('=' * 70)

# --- A1. Carga e histograma ---------------------------------------------------
img_bgr = cv2.imread(RUTA_IMG)
assert img_bgr is not None, f'No se pudo leer {RUTA_IMG}'
img_bgr = cv2.resize(img_bgr, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
h, w = img_gray.shape
print(f'[A1] Imagen cargada: {w}x{h} px (escala {ESCALA})')

plt.figure(figsize=(12, 4))
ax1 = plt.subplot(121); imshow(img_rgb, new_fig=False, title='A1. Original', color_img=True)
plt.subplot(122); plt.hist(img_gray.ravel(), bins=256, range=[0, 256]); plt.title('A1. Histograma (fondo no uniforme: no hay un umbral global)')
guardar('p1_A1_original_histograma.png'); plt.show(block=False)

# --- A2. Correccion del fondo no uniforme -------------------------------------
# Se estima el fondo en Lab con una mediana grande sobre la imagen reducida (el fondo ocupa la
# mayor parte de la imagen) y se mide la distancia de color de cada pixel al fondo estimado.
lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
chico = cv2.resize(lab, None, fx=1 / BG_REDUCCION, fy=1 / BG_REDUCCION, interpolation=cv2.INTER_AREA)
fondo = np.dstack([cv2.medianBlur(np.ascontiguousarray(chico[:, :, k]).astype(np.uint8), BG_MEDIANA)
                   for k in range(3)]).astype(np.float32)
fondo = cv2.resize(fondo, (w, h), interpolation=cv2.INTER_LINEAR)
fondo = cv2.GaussianBlur(fondo, (0, 0), 20)
dist = np.clip(np.sqrt(((lab - fondo) ** 2).sum(axis=2)), 0, 255).astype(np.uint8)
print(f'[A2] Distancia al fondo: percentiles 50/90/99 = {np.percentile(dist, [50, 90, 99])}')

plt.figure(figsize=(12, 4))
ax1 = plt.subplot(121); imshow(cv2.cvtColor(fondo.astype(np.uint8), cv2.COLOR_LAB2RGB), new_fig=False, title='A2. Fondo estimado', color_img=True)
plt.subplot(122, sharex=ax1, sharey=ax1); imshow(dist, new_fig=False, title='A2. Distancia de color al fondo')
guardar('p1_A2_fondo_corregido.png'); plt.show(block=False)

# --- A3. Umbralizacion (Otsu sobre la distancia al fondo) ---------------------
t_otsu, _ = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
umbral = t_otsu * FACTOR_OTSU
_, bw = cv2.threshold(dist, umbral, 255, cv2.THRESH_BINARY)
print(f'[A3] Otsu = {t_otsu:.0f} -> umbral usado = {umbral:.0f}')
plt.figure(); imshow(bw, new_fig=False, title=f'A3. Mascara binaria (umbral = {umbral:.0f}, Otsu = {t_otsu:.0f})')
guardar('p1_A3_mascara.png'); plt.show(block=False)

# --- A4. Morfologia: cierre + relleno de huecos + apertura --------------------
# Los bordes de cada objeto salen cerrados pero el interior (relieve) queda con huecos:
# se cierra, se rellena el contorno externo y se abre para sacar rebabas.
se_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
se_a = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
cerrada = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, se_c)
contornos, _ = cv2.findContours(cerrada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
rellena = np.zeros_like(bw)
cv2.drawContours(rellena, contornos, -1, 255, -1)
limpia = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, se_a)

plt.figure(figsize=(12, 4))
ax1 = plt.subplot(121); imshow(cerrada, new_fig=False, title='A4. Cierre')
plt.subplot(122, sharex=ax1, sharey=ax1); imshow(limpia, new_fig=False, title='A4. Relleno de huecos + apertura')
guardar('p1_A4_morfologia.png'); plt.show(block=False)

# --- A5. Componentes conexas --------------------------------------------------
n, etiquetas, stats, centroides = cv2.connectedComponentsWithStats(limpia, connectivity=8)
objetos = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= AREA_MIN]
print(f'[A5] Componentes conexas: {n - 1}; con area >= {AREA_MIN}: {len(objetos)}')

rng = np.random.RandomState(1)
paleta = rng.randint(60, 255, (n, 3)).astype(np.uint8); paleta[0] = 0
col = paleta[etiquetas].copy()
for i in range(1, n):
    if i not in objetos:
        col[etiquetas == i] = 0
plt.figure(); imshow(col, new_fig=False, title=f'A5. {len(objetos)} objetos etiquetados', color_img=True)
guardar('p1_A5_etiquetas.png'); plt.show(block=False)

# --- A6. Separar monedas de dados ---------------------------------------------
# Descriptores de forma (ver 'Factor de Forma.txt'): 1/Fp = P^2/A (circulo ideal = 12.57).
# El factor de forma del cuadrado (16) esta muy cerca del de un circulo con borde ruidoso, asi que
# se usa ademas la "redondez" = A / area del circulo minimo envolvente (circulo ~1, cuadrado ~0.64).
objs = []
for i in objetos:
    mk = (etiquetas == i).astype(np.uint8)
    cnt = contorno_de(mk)
    A = cv2.contourArea(cnt)
    P = cv2.arcLength(cnt, True)
    (_, _), r = cv2.minEnclosingCircle(cnt)
    objs.append(dict(id=i, mask=mk, cnt=cnt, A=A, P=P, invFp=P * P / A, redondez=A / (np.pi * r * r),
                     bbox=stats[i, :4], c=centroides[i], d=np.sqrt(4 * A / np.pi)))
    objs[-1]['tipo'] = 'moneda' if objs[-1]['redondez'] >= UMBRAL_REDONDEZ else 'dado'

print('[A6] id   centro        area    1/Fp  redondez  tipo')
for o in objs:
    print(f"      {o['id']:2d}  ({o['c'][0]:5.0f},{o['c'][1]:5.0f})  {o['A']:7.0f}  {o['invFp']:5.2f}  {o['redondez']:.3f}    {o['tipo']}")
monedas = [o for o in objs if o['tipo'] == 'moneda']
dados = [o for o in objs if o['tipo'] == 'dado']
print(f'[A6] Monedas: {len(monedas)} | Dados: {len(dados)}')

vis = img_rgb.copy()
for o in objs:
    color = (0, 200, 0) if o['tipo'] == 'moneda' else (255, 0, 0)
    cv2.drawContours(vis, [o['cnt']], -1, color, 4)
plt.figure(); imshow(vis, new_fig=False, title=f'A6. Monedas (verde): {len(monedas)} | Dados (rojo): {len(dados)}', color_img=True)
guardar('p1_A6_monedas_vs_dados.png'); plt.show(block=False)

# =============================================================================
# B. CLASIFICACION DE MONEDAS
# =============================================================================
print('=' * 70)
print('B. CLASIFICACION DE MONEDAS')
print('=' * 70)

# --- B1. Diametro y color de cada moneda --------------------------------------
# Color: saturacion HSV en el anillo exterior (el 50 c es dorado entero; la de 1 peso es bimetalica
# con anillo plateado) y en el centro.
hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
sat = hsv[:, :, 1]
yy, xx = np.mgrid[0:h, 0:w]
for o in monedas:
    cx, cy = o['c']
    rad = np.hypot(xx - cx, yy - cy) / (o['d'] / 2)
    o['s_centro'] = float(sat[rad < 0.5].mean())
    o['s_anillo'] = float(sat[(rad > 0.8) & (rad < 0.95) & (limpia > 0)].mean())
print('[B1]  id  diametro  S_centro  S_anillo')
for o in monedas:
    print(f"      {o['id']:2d}  {o['d']:7.1f}  {o['s_centro']:7.1f}  {o['s_anillo']:7.1f}")

# --- B2. Agrupamiento (kmeans de la catedra) en 3 clases por valor --------------
# Decision D1: las dos plateadas (con "10" y con San Martin) son la misma moneda de 10 centavos;
# se clasifica por diametro y color, no por el dibujo.
X = np.float32([[o['d'], o['s_centro'], o['s_anillo']] for o in monedas])
Xn = (X - X.mean(0)) / X.std(0)
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
_, lab_k, cen = cv2.kmeans(Xn, K_CLASES, None, crit, 20, cv2.KMEANS_PP_CENTERS)
lab_k = lab_k.ravel()
cen_real = cen * X.std(0) + X.mean(0)       # [diametro, S_centro, S_anillo] por cluster

# --- B3. Nombrar los clusters por sus caracteristicas fisicas -----------------
# anillo mas saturado = dorada entera (50 c); entre las otras dos, la mas grande = 1 peso.
idx_50 = int(np.argmax(cen_real[:, 2]))
resto = [k for k in range(K_CLASES) if k != idx_50]
idx_1p = max(resto, key=lambda k: cen_real[k, 0])
idx_10 = [k for k in resto if k != idx_1p][0]
nombre = {idx_10: '10 centavos', idx_50: '50 centavos', idx_1p: '1 peso'}
color_clase = {'10 centavos': (0, 120, 255), '50 centavos': (255, 200, 0), '1 peso': (220, 0, 220)}
for o, k in zip(monedas, lab_k):
    o['clase'] = nombre[k]
for k in range(K_CLASES):
    print(f"[B3] cluster {k} -> {nombre[k]:12s} diam={cen_real[k, 0]:.1f}  S_centro={cen_real[k, 1]:.0f}  S_anillo={cen_real[k, 2]:.0f}")

# --- B4/B5. Visualizacion y conteo --------------------------------------------
vis = img_rgb.copy()
for o in monedas:
    cv2.drawContours(vis, [o['cnt']], -1, color_clase[o['clase']], 5)
    cv2.putText(vis, o['clase'].replace(' centavos', 'c'), (int(o['c'][0]) - 40, int(o['c'][1]) + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
conteo = {c: sum(o['clase'] == c for o in monedas) for c in ['10 centavos', '50 centavos', '1 peso']}
total_cent = conteo['10 centavos'] * 0.10 + conteo['50 centavos'] * 0.50 + conteo['1 peso'] * 1.0
print('[B5] Conteo de monedas:')
for c, v in conteo.items():
    print(f'      {c:12s}: {v}')
print(f'      TOTAL: {sum(conteo.values())} monedas (suma de valores: ${total_cent:.2f})')
plt.figure(figsize=(9, 6)); imshow(vis, new_fig=False, color_img=True,
                                   title='B. ' + ' | '.join(f'{c}: {v}' for c, v in conteo.items()))
guardar('p1_B_clasificacion_monedas.png'); plt.show(block=False)

# =============================================================================
# C. DADOS
# =============================================================================
print('=' * 70)
print('C. DADOS')
print('=' * 70)

# --- C1. Recorte de cada dado -------------------------------------------------
# --- C2. Segmentacion de pips: huecos oscuros dentro de la zona clara del dado --
# La cara superior es la mas clara y frontal; los pips de las caras laterales aparecen deformados
# (elipses) por la perspectiva, por eso se filtran por circularidad y area.
fig_dados = plt.figure(figsize=(12, 6 * ((len(dados) + 1) // 2)))
vis = img_rgb.copy()
valores = []
for j, o in enumerate(dados):
    x, y, bw_, bh_ = o['bbox']
    m = 6
    y0, y1, x0, x1 = max(y - m, 0), min(y + bh_ + m, h), max(x - m, 0), min(x + bw_ + m, w)
    rec = img_gray[y0:y1, x0:x1]
    mk = o['mask'][y0:y1, x0:x1]
    # umbral de Otsu dentro del dado para separar claro (caras) de oscuro (pips / sombra)
    v = cv2.GaussianBlur(rec, (5, 5), 0)
    t_in, _ = cv2.threshold(v[mk > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    oscuro = ((v < t_in) & (mk > 0)).astype(np.uint8) * 255
    # el dado solo: se erosiona la mascara para no tomar su borde/sombra como pip
    interior = cv2.erode(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    oscuro = cv2.bitwise_and(oscuro, oscuro, mask=interior)
    oscuro = cv2.morphologyEx(oscuro, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # --- C3. Conteo de pips: componentes conexas filtradas por area y circularidad ---
    cs, _ = cv2.findContours(oscuro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pips = []
    for c in cs:
        A = cv2.contourArea(c); P = cv2.arcLength(c, True)
        if A <= 0:
            continue
        circ = 4 * np.pi * A / (P * P)
        rel = A / o['A']
        pips.append((c, A, circ, rel))
    ok_idx = [i for i, p in enumerate(pips) if PIP_AREA_REL[0] <= p[3] <= PIP_AREA_REL[1] and p[2] >= PIP_CIRC_MIN]
    ok = [pips[i] for i in ok_idx]
    print(f"[C3] dado {j + 1}: umbral interno={t_in:.0f}; candidatos={len(pips)}; pips validos={len(ok)}")
    for i, (c, A, circ, rel) in enumerate(pips):
        M = cv2.moments(c)
        print(f"        cand ({M['m10'] / M['m00']:.0f},{M['m01'] / M['m00']:.0f}) area_rel={rel:.4f} circ={circ:.2f} {'OK' if i in ok_idx else '--'}")
    valores.append(len(ok))
    o['valor'] = len(ok)

    salida = cv2.cvtColor(rec, cv2.COLOR_GRAY2RGB)
    for i, (c, A, circ, rel) in enumerate(pips):
        cv2.drawContours(salida, [c], -1, (0, 255, 0) if i in ok_idx else (255, 0, 0), 2)
    plt.figure(fig_dados.number)
    plt.subplot(len(dados), 3, 3 * j + 1); imshow(cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), new_fig=False, color_img=True, title=f'C1. Dado {j + 1}')
    plt.subplot(len(dados), 3, 3 * j + 2); imshow(oscuro, new_fig=False, title='C2. Zonas oscuras (candidatos a pip)')
    plt.subplot(len(dados), 3, 3 * j + 3); imshow(salida, new_fig=False, color_img=True, title=f'C3. Verde = pip valido -> {len(ok)}')
    # --- C4/C5 sobre la imagen completa ---
    cv2.drawContours(vis, [o['cnt']], -1, (255, 0, 0), 5)
    cv2.putText(vis, str(o['valor']), (int(o['c'][0]) - 25, int(o['c'][1]) + 25), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 6)
plt.figure(fig_dados.number); guardar('p1_C_dados_pips.png'); plt.show(block=False)

print(f'[C5] Dados detectados: {len(dados)} | valores de la cara superior: {valores} | suma: {sum(valores)}')
plt.figure(figsize=(9, 6)); imshow(vis, new_fig=False, color_img=True, title=f'C. Valores de dados: {valores}')
guardar('p1_C_valores_sobre_imagen.png')

print('=' * 70)
print('RESUMEN: ' + ', '.join(f'{v} x {c}' for c, v in conteo.items()) + f' | dados: {valores}')
plt.show()
