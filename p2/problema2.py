# TP2 - Problema 2: patentes
# A. Detectar la placa y segmentarla
# B. Segmentar los caracteres de la placa
import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

CARPETA = os.path.dirname(os.path.abspath(__file__))
PATRON_IMAGENES = os.path.join(CARPETA, '..', 'info', 'img', 'img*.png')
CARPETA_FIGURAS = os.path.join(CARPETA, 'informe_figuras')
os.makedirs(CARPETA_FIGURAS, exist_ok=True)

# No usamos un umbral fijo. Probamos todos los niveles de gris y elegimos el que deja 6 caracteres alineados.
# Estos valores son de la forma de una patente:
ASPECTO_MIN = 1.0       # relación alto/ancho mínima de un carácter (la "M" inclinada de img03 da 1,1)
ASPECTO_MAX = 3.5       # relación alto/ancho máxima (el "1" es muy angosto)
TOL_ALTURA = 0.25       # dos caracteres vecinos tienen casi la misma altura
TOL_VERTICAL = 0.5      # y están en la misma línea
DIST_VECINO = 1.5       # y están cerca
CARACTERES = 6          # una patente tiene 6 caracteres
# Márgenes para pasar de los caracteres a la placa entera, medidos en alturas de carácter
MARGEN_ARRIBA, MARGEN_ABAJO, MARGEN_COSTADO = 0.7, 0.5, 0.4

# Con False se ve solo la figura resumen. Las figuras se guardan igual.
MOSTRAR_CADA_IMAGEN = True


def mostrar_figura(archivo):
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_FIGURAS, archivo), dpi=110, bbox_inches='tight')
    if MOSTRAR_CADA_IMAGEN:
        plt.show()
    else:
        plt.close()


def candidatos_caracter(binaria):
    """Busca las componentes que tienen forma de carácter."""
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8, ltype=cv2.CV_32S)
    cajas, ids = [], []
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        if ASPECTO_MIN <= h / w <= ASPECTO_MAX:
            cajas.append((int(x), int(y), int(w), int(h)))
            ids.append(i)
    return cajas, ids, etiquetas


def imreconstruct(marker, mask, kernel=None):
    """Reconstrucción morfológica."""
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
    """Borra los objetos que tocan el borde."""
    marker = img.copy()
    marker[1:-1, 1:-1] = 0
    border_elements = imreconstruct(marker=marker, mask=img)
    return cv2.subtract(img, border_elements)


def son_vecinos(a, b):
    """Dos caracteres son vecinos si tienen la misma altura, están en la misma línea y están cerca."""
    xa, ya, wa, ha = a
    xb, yb, wb, hb = b
    h = max(ha, hb)
    return (abs(ha - hb) <= TOL_ALTURA * h
            and abs((ya + ha / 2) - (yb + hb / 2)) <= TOL_VERTICAL * h
            and abs((xa + wa / 2) - (xb + wb / 2)) <= DIST_VECINO * h)


def agrupar(cajas):
    """Junta en un grupo a los candidatos que son vecinos entre sí."""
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
    """Rectángulo que encierra a todas las cajas."""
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
    print()
    print(f'IMAGEN {nombre} ({ancho}x{alto})')

    # A. Detección de la placa

    # A1. Probamos Otsu sobre toda la imagen para comparar
    t_otsu, bin_otsu = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    grupos_otsu = [g for g in agrupar(candidatos_caracter(bin_otsu)[0]) if len(g) == CARACTERES]
    print(f'A1. Otsu global: {t_otsu:.0f}. Filas de 6 caracteres que aparecen: {len(grupos_otsu)}')

    # A2. Binarizamos con cada nivel de gris de la imagen y buscamos grupos de 6 caracteres
    detecciones = []
    for T in np.unique(gris):
        for g in agrupar(candidatos_caracter(binarizar(gris, T))[0]):
            if len(g) == CARACTERES:
                detecciones.append((int(T), caja_que_encierra(g), g))
    print(f'A2. Probamos {len(np.unique(gris))} umbrales. Encontramos {len(detecciones)} grupos de 6 caracteres.')
    if not detecciones:
        print('A2. No encontramos ninguna patente.')
        continue

    # A3. Votación. Cada grupo de 6 es un voto para ese lugar. La placa es el lugar con más votos.
    lugares = []
    for T, caja, g in detecciones:
        encontrado = False
        for lugar in lugares:
            if se_solapan(lugar['caja'], caja):
                lugar['votos'].append((T, g))
                encontrado = True
                break
        if not encontrado:
            lugares.append({'caja': caja, 'votos': [(T, g)]})
    lugares.sort(key=lambda l: len(l['votos']), reverse=True)
    for k, lugar in enumerate(lugares):
        umbrales = [T for T, _ in lugar['votos']]
        texto = ' (es la placa)' if k == 0 else ''
        print(f"A3. Lugar {k + 1}: {len(umbrales)} votos, umbrales de {min(umbrales)} a {max(umbrales)}{texto}")
    placa = lugares[0]

    # A4. Usamos el umbral del medio de los que votaron y recortamos la placa con un margen
    T_placa, caracteres_A = placa['votos'][len(placa['votos']) // 2]
    x0, y0, x1, y1 = caja_que_encierra(caracteres_A)
    h_car = int(np.median([c[3] for c in caracteres_A]))
    px0 = max(0, int(x0 - MARGEN_COSTADO * h_car))
    px1 = min(ancho, int(x1 + MARGEN_COSTADO * h_car))
    py0 = max(0, int(y0 - MARGEN_ARRIBA * h_car))
    py1 = min(alto, int(y1 + MARGEN_ABAJO * h_car))
    placa_rgb = img_rgb[py0:py1, px0:px1]
    print(f'A4. Umbral elegido: {T_placa}. Altura de los caracteres: {h_car}. '
          f'Tamaño de la placa: {px1 - px0}x{py1 - py0}')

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
    plt.xlabel('Umbral T'); plt.ylabel(f'grupos de {CARACTERES}'); plt.title(f'A2. Barrido de umbrales (en rojo el elegido, T = {T_placa})')
    plt.subplot(234); plt.imshow(vis_lugares); plt.title('A3. Lugares votados (la placa en verde)'); plt.axis('off')
    plt.subplot(235); plt.imshow(dibujar_cajas(cv2.cvtColor(binarizar(gris, T_placa), cv2.COLOR_GRAY2RGB), caracteres_A, (0, 255, 0), 2))
    plt.title(f'A4. Binarización con T = {T_placa}'); plt.axis('off')
    plt.subplot(236); plt.imshow(vis_placa); plt.title('A4. Placa detectada'); plt.axis('off')
    plt.suptitle(f'{nombre}: detección de la placa')
    mostrar_figura(f'p2_{nombre}_A_placa.png')

    # B. Segmentación de caracteres

    # B1. Binarizamos el recorte y borramos lo que toca el borde (restos del marco y del paragolpes)
    placa_gris = gris[py0:py1, px0:px1]
    placa_bin_completa = binarizar(placa_gris, T_placa)
    placa_bin = imclearborder(placa_bin_completa)

    # B2. Buscamos los caracteres y nos quedamos con el grupo más grande
    candidatos, ids, etiquetas = candidatos_caracter(placa_bin)
    grupos = agrupar(candidatos)
    caracteres = max(grupos, key=len)
    caracteres.sort(key=lambda c: c[0])        # de izquierda a derecha
    id_de = dict(zip(candidatos, ids))
    descartados = [c for c in candidatos if c not in caracteres]
    print(f'B2. Candidatos: {len(candidatos)}. Caracteres: {len(caracteres)}. Descartados: {len(descartados)}')

    # B3. El espacio más grande separa las letras de los números
    espacios = [caracteres[i + 1][0] - (caracteres[i][0] + caracteres[i][2]) for i in range(len(caracteres) - 1)]
    corte = int(np.argmax(espacios)) + 1
    print(f'B3. Espacios entre caracteres: {espacios}. Quedan grupos de {corte} y {len(caracteres) - corte}.')

    vis_car = dibujar_cajas(placa_rgb, descartados, (255, 0, 0))
    for i, (x, y, w, h) in enumerate(caracteres):
        color = (0, 255, 0) if i < corte else (0, 160, 255)
        cv2.rectangle(vis_car, (x, y), (x + w - 1, y + h - 1), color, 1)

    plt.figure(figsize=(18, 7))
    plt.subplot(2, 4, 1); plt.imshow(placa_rgb); plt.title('Placa'); plt.axis('off')
    plt.subplot(2, 4, 2); plt.imshow(placa_bin_completa, cmap='gray'); plt.title(f'B1. Binarizada (T = {T_placa})'); plt.axis('off')
    plt.subplot(2, 4, 3); plt.imshow(placa_bin, cmap='gray'); plt.title('B1. Sin objetos que tocan el borde'); plt.axis('off')
    plt.subplot(2, 4, 4); plt.imshow(vis_car); plt.title('B2 y B3. Caracteres encontrados'); plt.axis('off')
    for i, caja in enumerate(caracteres):
        x, y, w, h = caja
        solo_caracter = np.uint8(etiquetas[y:y + h, x:x + w] == id_de[caja]) * 255
        plt.subplot(2, len(caracteres), len(caracteres) + i + 1)
        plt.imshow(solo_caracter, cmap='gray'); plt.title(f'Carácter {i + 1}'); plt.axis('off')
    plt.suptitle(f'{nombre}: segmentación de caracteres')
    mostrar_figura(f'p2_{nombre}_B_caracteres.png')

    resumen.append({'nombre': nombre, 'placa': vis_car, 'T': T_placa, 'votos': len(placa['votos']),
                    'n_car': len(caracteres), 'grupos': (corte, len(caracteres) - corte)})

# Resumen de las 12 imágenes
print()
print('RESUMEN')
for r in resumen:
    print(f"{r['nombre']}: umbral {r['T']}, {r['votos']} votos, {r['n_car']} caracteres "
          f"(grupos de {r['grupos'][0]} y {r['grupos'][1]})")
ok = sum(r['n_car'] == CARACTERES and r['grupos'] == (3, 3) for r in resumen)
print(f'Placas con 6 caracteres en dos grupos de 3: {ok} de {len(resumen)}')

columnas = 3
filas = int(np.ceil(len(resumen) / columnas))
plt.figure(figsize=(5 * columnas, 2.2 * filas))
for i, r in enumerate(resumen):
    plt.subplot(filas, columnas, i + 1)
    plt.imshow(r['placa']); plt.title(f"{r['nombre']}: {r['n_car']} caracteres"); plt.axis('off')
plt.suptitle('Placas detectadas y caracteres segmentados')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_FIGURAS, 'p2_resumen.png'), dpi=110, bbox_inches='tight')
plt.show()
