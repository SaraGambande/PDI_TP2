# TP2 - Problema 2: Detección de patentes
#   A. Detectar automáticamente la placa patente y segmentarla
#   B. Segmentar los caracteres de la placa detectada
import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

CARPETA = os.path.dirname(os.path.abspath(__file__))
PATRON_IMAGENES = os.path.join(CARPETA, '..', 'info', 'img', 'img*.png')
CARPETA_FIGURAS = os.path.join(CARPETA, 'informe_figuras')
os.makedirs(CARPETA_FIGURAS, exist_ok=True)

# NINGÚN UMBRAL DE INTENSIDAD ES FIJO: se prueban todos los niveles de gris de la imagen y el umbral lo elige
# el propio criterio de "patente" (6 caracteres alineados). Los números fijos que quedan son descriptores de
# FORMA (U7) tomados de la geometría de una patente, no se encontró forma de calcularlos desde la imagen:
ASPECTO_MIN = 1.0       # relación alto/ancho de un carácter. La pista de la cátedra dice ~1.5-3.0; se amplió
ASPECTO_MAX = 3.5       # porque con la perspectiva la "M" inclinada de img03 da ~1.1 y el "1" es muy angosto (>3)
TOL_ALTURA = 0.25       # dos caracteres vecinos tienen la misma altura (diferencia <= 25 % de la altura)
TOL_VERTICAL = 0.5      # y están sobre la misma línea (centros a menos de media altura en y)
DIST_VECINO = 1.5       # y están cerca (centros a menos de 1,5 alturas en x)
CARACTERES = 6          # una patente tiene 6 caracteres: 2 grupos de 3
# Márgenes para pasar de la caja de los caracteres a la placa completa (en alturas de carácter): arriba está
# la franja "REPÚBLICA ARGENTINA", abajo una franja angosta y a los costados el marco.
MARGEN_ARRIBA, MARGEN_ABAJO, MARGEN_COSTADO = 0.7, 0.5, 0.4

# Pon MOSTRAR_CADA_IMAGEN = False para ver solo la figura resumen (las figuras se guardan igual).
MOSTRAR_CADA_IMAGEN = True


def mostrar_figura(archivo):
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_FIGURAS, archivo), dpi=110, bbox_inches='tight')
    if MOSTRAR_CADA_IMAGEN:
        plt.show()
    else:
        plt.close()


def candidatos_caracter(binaria):
    """Componentes conectadas (U3, conectividad 8) con forma de carácter: relación alto/ancho entre
    ASPECTO_MIN y ASPECTO_MAX. Devuelve las cajas (x, y, w, h), su etiqueta y la imagen de etiquetas."""
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8, ltype=cv2.CV_32S)
    cajas, ids = [], []
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        if ASPECTO_MIN <= h / w <= ASPECTO_MAX:
            cajas.append((int(x), int(y), int(w), int(h)))
            ids.append(i)
    return cajas, ids, etiquetas


def imreconstruct(marker, mask, kernel=None):
    """Reconstrucción morfológica (código de la cátedra, U6)."""
    if kernel is None:
        kernel = np.ones((3, 3), np.uint8)
    while True:
        expanded = cv2.dilate(marker, kernel)
        expanded_intersection = cv2.bitwise_and(src1=expanded, src2=mask)
        if (marker == expanded_intersection).all():
            break
        marker = expanded_intersection
    return expanded_intersection


def imclearborder(img):
    """Elimina los objetos que tocan el borde (código de la cátedra, U6)."""
    marker = img.copy()
    marker[1:-1, 1:-1] = 0
    border_elements = imreconstruct(marker=marker, mask=img)
    return cv2.subtract(img, border_elements)


def son_vecinos(a, b):
    """Dos caracteres de una misma patente: misma altura, misma línea y cerca. Todo relativo a la altura."""
    xa, ya, wa, ha = a
    xb, yb, wb, hb = b
    h = max(ha, hb)
    return (abs(ha - hb) <= TOL_ALTURA * h
            and abs((ya + ha / 2) - (yb + hb / 2)) <= TOL_VERTICAL * h
            and abs((xa + wa / 2) - (xb + wb / 2)) <= DIST_VECINO * h)


def agrupar(cajas):
    """Une en un mismo grupo a los candidatos que son vecinos (directa o indirectamente, en cadena)."""
    grupo = list(range(len(cajas)))

    def raiz(i):
        while grupo[i] != i:
            i = grupo[i]
        return i

    for i in range(len(cajas)):
        for j in range(i + 1, len(cajas)):
            if son_vecinos(cajas[i], cajas[j]):
                grupo[raiz(i)] = raiz(j)
    grupos = {}
    for i, caja in enumerate(cajas):
        grupos.setdefault(raiz(i), []).append(caja)
    return list(grupos.values())


def caja_que_encierra(cajas):
    """(x0, y0, x1, y1) del rectángulo que encierra a todas las cajas."""
    c = np.array(cajas)
    return c[:, 0].min(), c[:, 1].min(), (c[:, 0] + c[:, 2]).max(), (c[:, 1] + c[:, 3]).max()


def se_solapan(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def binarizar(gris, T):
    _, binaria = cv2.threshold(gris, int(T), 255, cv2.THRESH_BINARY)
    return binaria


def dibujar_cajas(img, cajas, color, grosor=1):
    salida = img.copy()
    for x, y, w, h in cajas:
        cv2.rectangle(salida, (x, y), (x + w - 1, y + h - 1), color, grosor)
    return salida


resumen = []
for ruta in sorted(glob.glob(PATRON_IMAGENES)):
    nombre = os.path.splitext(os.path.basename(ruta))[0]
    img = cv2.imread(ruta)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    alto, ancho = gris.shape
    print('=' * 70)
    print(f'{nombre}  ({ancho}x{alto} px)')
    print('=' * 70)

    # =========================================================================
    # A. DETECCIÓN DE LA PLACA
    # =========================================================================
    # --- A1. ¿Alcanza con un umbral global? ----------------------------------
    # Los caracteres son blancos sobre fondo negro, pero la iluminación cambia entre imágenes y la placa es
    # una parte muy chica de la escena: Otsu se acomoda al auto y al piso, no a la placa.
    t_otsu, bin_otsu = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    grupos_otsu = [g for g in agrupar(candidatos_caracter(bin_otsu)[0]) if len(g) == CARACTERES]
    print(f'[A1] Otsu global = {t_otsu:.0f} -> grupos de {CARACTERES} caracteres alineados: {len(grupos_otsu)}')

    # --- A2. Barrido de umbrales ---------------------------------------------
    # En lugar de fijar un umbral se binariza con TODOS los niveles de gris presentes en la imagen. En cada
    # binarización se buscan componentes con forma de carácter (A/W, U7) y se agrupan por alineación; un grupo
    # de 6 es una posible patente y se anota como un "voto" para ese lugar de la imagen.
    detecciones = []                      # (T, caja que encierra al grupo, cajas de los caracteres)
    for T in np.unique(gris):
        for g in agrupar(candidatos_caracter(binarizar(gris, T))[0]):
            if len(g) == CARACTERES:
                detecciones.append((int(T), caja_que_encierra(g), g))
    print(f'[A2] Umbrales probados: {len(np.unique(gris))} | grupos de {CARACTERES} encontrados: {len(detecciones)}')
    if not detecciones:
        print('[A2] No se encontró ninguna patente')
        continue

    # --- A3. Votación --------------------------------------------------------
    # Las detecciones que se solapan corresponden al mismo lugar. La placa real aparece en muchos umbrales
    # seguidos (los caracteres siguen separados del fondo en un rango amplio), un objeto que de casualidad
    # parece una fila de caracteres aparece en pocos. Se elige el lugar con más votos (como en Hough, U3).
    lugares = []
    for T, caja, g in detecciones:
        for lugar in lugares:
            if se_solapan(lugar['caja'], caja):
                lugar['votos'].append((T, g))
                break
        else:
            lugares.append({'caja': caja, 'votos': [(T, g)]})
    lugares.sort(key=lambda l: len(l['votos']), reverse=True)
    for k, lugar in enumerate(lugares):
        umbrales = [T for T, _ in lugar['votos']]
        print(f"[A3] Lugar {k + 1}: caja {tuple(int(v) for v in lugar['caja'])} | votos = {len(umbrales)} "
              f"| umbrales {min(umbrales)}..{max(umbrales)}{'  <- PLACA' if k == 0 else ''}")
    placa = lugares[0]

    # --- A4. Segmentación de la placa ----------------------------------------
    # De los umbrales que votaron se toma el del medio: es la binarización más "estable" para esta placa
    # (lejos de los dos extremos, donde los caracteres empiezan a pegarse al marco o a cortarse).
    T_placa, caracteres_A = placa['votos'][len(placa['votos']) // 2]
    x0, y0, x1, y1 = caja_que_encierra(caracteres_A)
    h_car = int(np.median([c[3] for c in caracteres_A]))
    px0 = max(0, int(x0 - MARGEN_COSTADO * h_car))
    px1 = min(ancho, int(x1 + MARGEN_COSTADO * h_car))
    py0 = max(0, int(y0 - MARGEN_ARRIBA * h_car))
    py1 = min(alto, int(y1 + MARGEN_ABAJO * h_car))
    placa_rgb = img_rgb[py0:py1, px0:px1]
    print(f'[A4] Umbral elegido T = {T_placa} | altura de carácter = {h_car} px | '
          f'placa: x={px0}..{px1}, y={py0}..{py1} ({px1 - px0}x{py1 - py0} px)')

    votos_por_T = np.zeros(256, int)
    for T, _, _ in detecciones:
        votos_por_T[T] += 1
    vis_lugares = img_rgb.copy()
    for k, lugar in enumerate(lugares):
        a0, b0, a1, b1 = lugar['caja']
        color = (0, 255, 0) if k == 0 else (255, 0, 0)
        cv2.rectangle(vis_lugares, (int(a0), int(b0)), (int(a1), int(b1)), color, 2)
        cv2.putText(vis_lugares, str(len(lugar['votos'])), (int(a0), int(b0) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    vis_placa = img_rgb.copy()
    cv2.rectangle(vis_placa, (px0, py0), (px1, py1), (0, 255, 0), 2)

    plt.figure(figsize=(18, 9))
    plt.subplot(231); plt.imshow(img_rgb); plt.title('Original'); plt.axis('off')
    plt.subplot(232); plt.imshow(bin_otsu, cmap='gray'); plt.title(f'A1. Otsu global (T={t_otsu:.0f}): {len(grupos_otsu)} patentes'); plt.axis('off')
    plt.subplot(233); plt.bar(np.arange(256), votos_por_T); plt.axvline(T_placa, color='r')
    plt.xlabel('Umbral T'); plt.ylabel(f'grupos de {CARACTERES}'); plt.title(f'A2. Barrido de umbrales (rojo: T elegido = {T_placa})')
    plt.subplot(234); plt.imshow(vis_lugares); plt.title('A3. Lugares y votos (verde = placa)'); plt.axis('off')
    plt.subplot(235); plt.imshow(dibujar_cajas(cv2.cvtColor(binarizar(gris, T_placa), cv2.COLOR_GRAY2RGB), caracteres_A, (0, 255, 0), 2))
    plt.title(f'A4. Binarización con T = {T_placa}'); plt.axis('off')
    plt.subplot(236); plt.imshow(vis_placa); plt.title('A4. Placa detectada'); plt.axis('off')
    plt.suptitle(f'{nombre} - A. Detección de la placa')
    mostrar_figura(f'p2_{nombre}_A_placa.png')

    # =========================================================================
    # B. SEGMENTACIÓN DE CARACTERES
    # =========================================================================
    # --- B1. Binarización de la placa ----------------------------------------
    # Se trabaja SOLO sobre el recorte de la placa, con el umbral elegido en A4. Al recortar, el marco de la
    # placa y el paragolpes quedan cortados y tocan el borde del recorte; los caracteres no (por los márgenes
    # de A4). Se eliminan los objetos que tocan el borde con la reconstrucción morfológica (U6).
    placa_gris = gris[py0:py1, px0:px1]
    placa_bin_completa = binarizar(placa_gris, T_placa)
    placa_bin = imclearborder(placa_bin_completa)

    # --- B2. Componentes con forma de carácter y alineadas ---------------------
    candidatos, ids, etiquetas = candidatos_caracter(placa_bin)
    grupos = agrupar(candidatos)
    caracteres = max(grupos, key=len)          # el grupo más grande: los caracteres de la patente
    caracteres.sort(key=lambda c: c[0])        # de izquierda a derecha
    id_de = dict(zip(candidatos, ids))
    descartados = [c for c in candidatos if c not in caracteres]
    print(f'[B2] Candidatos en la placa: {len(candidatos)} | caracteres: {len(caracteres)} | '
          f'descartados (no alineados): {len(descartados)}')

    # --- B3. Dos grupos de 3 ---------------------------------------------------
    # El espacio más grande entre dos caracteres consecutivos separa las letras de los números.
    espacios = [caracteres[i + 1][0] - (caracteres[i][0] + caracteres[i][2]) for i in range(len(caracteres) - 1)]
    corte = int(np.argmax(espacios)) + 1
    print(f'[B3] Espacios entre caracteres: {espacios} -> grupos de {corte} y {len(caracteres) - corte}')

    vis_car = dibujar_cajas(placa_rgb, descartados, (255, 0, 0))
    for i, (x, y, w, h) in enumerate(caracteres):
        color = (0, 255, 0) if i < corte else (0, 160, 255)
        cv2.rectangle(vis_car, (x, y), (x + w - 1, y + h - 1), color, 1)

    plt.figure(figsize=(18, 7))
    plt.subplot(2, 4, 1); plt.imshow(placa_rgb); plt.title('Placa'); plt.axis('off')
    plt.subplot(2, 4, 2); plt.imshow(placa_bin_completa, cmap='gray'); plt.title(f'B1. Binarizada (T = {T_placa})'); plt.axis('off')
    plt.subplot(2, 4, 3); plt.imshow(placa_bin, cmap='gray'); plt.title('B1. Sin objetos que tocan el borde'); plt.axis('off')
    plt.subplot(2, 4, 4); plt.imshow(vis_car); plt.title('B2/B3. Caracteres (verde/celeste), descartados (rojo)'); plt.axis('off')
    for i, caja in enumerate(caracteres):
        x, y, w, h = caja
        solo_caracter = np.uint8(etiquetas[y:y + h, x:x + w] == id_de[caja]) * 255   # solo esa componente
        plt.subplot(2, len(caracteres), len(caracteres) + i + 1)
        plt.imshow(solo_caracter, cmap='gray'); plt.title(f'Carácter {i + 1}'); plt.axis('off')
    plt.suptitle(f'{nombre} - B. Segmentación de caracteres ({len(caracteres)} caracteres)')
    mostrar_figura(f'p2_{nombre}_B_caracteres.png')

    resumen.append({'nombre': nombre, 'placa': vis_car, 'T': T_placa, 'votos': len(placa['votos']),
                    'n_car': len(caracteres), 'grupos': (corte, len(caracteres) - corte)})

# =============================================================================
# RESUMEN
# =============================================================================
print('=' * 70)
print('RESUMEN')
print('=' * 70)
for r in resumen:
    print(f"{r['nombre']}: T = {r['T']:3d} | votos = {r['votos']:3d} | caracteres = {r['n_car']} "
          f"(grupos {r['grupos'][0]}+{r['grupos'][1]})")
ok = sum(r['n_car'] == CARACTERES and r['grupos'] == (3, 3) for r in resumen)
print(f'Placas con 6 caracteres en 2 grupos de 3: {ok}/{len(resumen)}')

columnas = 3
filas = int(np.ceil(len(resumen) / columnas))
plt.figure(figsize=(5 * columnas, 2.2 * filas))
for i, r in enumerate(resumen):
    plt.subplot(filas, columnas, i + 1)
    plt.imshow(r['placa']); plt.title(f"{r['nombre']}: {r['n_car']} caracteres"); plt.axis('off')
plt.suptitle('Resumen: placas detectadas y caracteres segmentados')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_FIGURAS, 'p2_resumen.png'), dpi=110, bbox_inches='tight')
plt.show()
