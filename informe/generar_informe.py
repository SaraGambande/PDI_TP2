# Genera informe/Informe_TP2_PDI.pdf con reportlab (las figuras salen de p1/informe_figuras/).
# Uso: python generar_informe.py   (correr antes p1/problema1.py para regenerar las figuras)
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, KeepTogether)

AQUI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(AQUI, '..', 'p1', 'informe_figuras')
SALIDA = os.path.join(AQUI, 'Informe_TP2_PDI.pdf')
INTEGRANTES = []   # completar, ej: ['Apellido, Nombre', ...]

ss = getSampleStyleSheet()
cuerpo = ParagraphStyle('cuerpo', parent=ss['BodyText'], alignment=TA_JUSTIFY, fontSize=10.5, leading=14.5, spaceAfter=6)
h1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=16, spaceBefore=10, spaceAfter=8, textColor=colors.HexColor('#1F3A5F'))
h2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=12.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor('#1F3A5F'))
epigrafe = ParagraphStyle('epi', parent=cuerpo, fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.HexColor('#444444'), spaceAfter=10)
portada_t = ParagraphStyle('pt', parent=ss['Title'], fontSize=24, leading=30, spaceAfter=14)
portada_s = ParagraphStyle('ps', parent=cuerpo, alignment=TA_CENTER, fontSize=12, leading=18)
vineta = ParagraphStyle('vin', parent=cuerpo, leftIndent=14, bulletIndent=2, spaceAfter=3)

n_fig = [0]
def P(t): return Paragraph(t, cuerpo)
def B(t): return Paragraph(t, vineta, bulletText='•')
def figura(archivo, texto, ancho=16.5):
    n_fig[0] += 1
    ruta = os.path.join(FIG, archivo)
    w, h = ImageReader(ruta).getSize()
    img = Image(ruta, width=ancho * cm, height=ancho * cm * h / w)
    return KeepTogether([img, Paragraph(f'<b>Figura {n_fig[0]}.</b> {texto}', epigrafe)])

def pie(canvas, doc):
    canvas.saveState(); canvas.setFont('Helvetica', 8); canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, 'UNR | TUIA | Procesamiento de Imágenes I - TP N° 2 (2026, 2° semestre)')
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f'{doc.page}')
    canvas.restoreState()

E = []
# ------------------------------------------------------------------ portada
E += [Spacer(1, 5 * cm),
      Paragraph('Universidad Nacional de Rosario<br/>Facultad de Ciencias Exactas, Ingeniería y Agrimensura<br/>Tecnicatura Universitaria en Inteligencia Artificial', portada_s),
      Spacer(1, 1.5 * cm),
      Paragraph('Procesamiento de Imágenes I', portada_t),
      Paragraph('Trabajo Práctico N° 2 - 2026 - 2° semestre', portada_s),
      Spacer(1, 0.8 * cm),
      Paragraph('<b>Problema 1: Detección y clasificación de monedas y dados</b>', portada_s)]
if INTEGRANTES:
    E += [Spacer(1, 1.5 * cm), Paragraph('Integrantes: ' + '; '.join(INTEGRANTES), portada_s)]
E += [PageBreak()]

# ------------------------------------------------------------------ 1. Descripción
E += [Paragraph('1. Descripción del ejercicio', h1),
      P('El enunciado entrega una fotografía (<i>monedas.jpg</i>, 3871×2681 píxeles) con monedas y dados de distinto valor y '
        'tamaño apoyados sobre un fondo de intensidad no uniforme. Se pide elaborar un algoritmo que, de forma automática:'),
      B('<b>A.</b> Segmente las monedas y los dados.'),
      B('<b>B.</b> Clasifique los distintos tipos de monedas y realice un conteo.'),
      B('<b>C.</b> Determine el número que muestra la cara superior de cada dado y realice un conteo.'),
      P('Además, el script debe informar y mostrar el resultado de cada etapa de procesamiento. Por eso el programa '
        '(<i>p1/problema1.py</i>) imprime los valores calculados en cada paso y muestra y guarda una figura por etapa; '
        'esas figuras son las capturas intermedias que se incluyen en este informe.'),
      P('La implementación usa únicamente las herramientas vistas en la cátedra: OpenCV (<i>cv2</i>), NumPy y Matplotlib. '
        'Para acelerar el procesamiento se trabaja a media resolución (1936×1340 píxeles); todas las áreas y diámetros '
        'que se informan están en esa escala.'),
      figura('p1_A1_original_histograma.png', 'Imagen original (a media resolución) e histograma de grises. El histograma es '
             'bimodal por el degradado de iluminación del fondo (oscuro a la izquierda, claro a la derecha) y no por la presencia '
             'de objetos: un umbral global no puede separar las monedas del fondo.', 16)]

# ------------------------------------------------------------------ 2. Análisis de problemas
E += [Paragraph('2. Análisis de los problemas enfrentados', h1),
      P('Antes de implementar, la inspección de la imagen y las primeras pruebas mostraron las siguientes dificultades:'),
      B('<b>Fondo no uniforme.</b> El degradado hace que el gris del fondo a la derecha sea similar al de las monedas plateadas '
        'a la izquierda. Ningún umbral global funciona (Figura 1).'),
      B('<b>Bordes tenues y relieve interno.</b> Los bordes de algunas monedas casi no contrastan con el fondo y el interior de '
        'cada moneda (relieve, inscripciones) genera muchos huecos en la máscara binaria.'),
      B('<b>Dados vs. monedas.</b> Hay que distinguir ambas familias de objetos. Según el factor de forma de la cátedra, '
        'un círculo ideal tiene P²/A = 4π ≈ 12,57 y un cuadrado 16; con bordes ruidosos ambos valores se superponen.'),
      B('<b>Tipos de moneda de apariencia dispar.</b> Hay dos diseños de moneda plateada (uno con el "10" y otro con el '
        'retrato de San Martín) que corresponden a la misma denominación de 10 centavos, mientras que la moneda dorada '
        'de 50 centavos y la bimetálica de 1 peso tienen tamaño parecido entre sí.'),
      B('<b>Dados en perspectiva.</b> Además de la cara superior se ven caras laterales con sus puntos deformados en elipses, '
        'y la sombra proyectada también es oscura. Contar todos los puntos oscuros daría un valor equivocado.')]

# ------------------------------------------------------------------ 3. Técnicas
E += [Paragraph('3. Técnicas utilizadas', h1), Paragraph('3.1 Etapa A: segmentación', h2),
      P('<b>Corrección del fondo (Figura 2).</b> Se estima el fondo en el espacio de color CIELAB con una mediana de ventana grande '
        'sobre una versión reducida a 1/8 de la imagen (la ventana equivalente es mayor que una moneda y el fondo ocupa la mayor '
        'parte de la imagen, por lo que la mediana lo reconstruye sin los objetos). Luego se calcula la distancia euclídea de color '
        'de cada píxel al fondo estimado. Esta imagen de distancia tiene fondo casi uniforme y los objetos destacados.'),
      figura('p1_A2_fondo_corregido.png', 'Izquierda: fondo estimado (mediana en Lab sobre la imagen reducida). Derecha: distancia de color '
             'de cada píxel al fondo; la iluminación desigual desapareció.', 15),
      P('<b>Umbralización (Figura 3).</b> Se aplica el método de Otsu sobre la distancia (umbral 51) y se usa el 70% de ese valor '
        '(umbral 36) para no perder los bordes tenues de las monedas.'),
      figura('p1_A3_mascara.png', 'Máscara binaria tras el umbral (36 sobre la distancia al fondo). Los bordes de las monedas quedan '
             'cerrados pero el interior tiene huecos.', 10),
      P('<b>Morfología (Figura 4).</b> Se aplica un cierre con elemento estructurante elíptico de 15×15 para cerrar discontinuidades, '
        'se rellenan los huecos tomando el contorno externo de cada objeto (<i>findContours</i> + <i>drawContours</i> relleno) '
        'y se aplica una apertura de 15×15 para eliminar rebabas.'),
      figura('p1_A4_morfologia.png', 'Izquierda: resultado del cierre. Derecha: contornos externos rellenados y apertura; cada objeto es '
             'ahora una región compacta.', 15),
      P('<b>Componentes conexas (Figura 5).</b> Con <i>connectedComponentsWithStats</i> se etiquetan las regiones y se descartan las de '
        'área menor a 3000 píxeles. Resultan 19 objetos.'),
      figura('p1_A5_etiquetas.png', 'Los 19 objetos detectados, cada uno con una etiqueta de color distinta.', 10),
      P('<b>Separación de monedas y dados (Figura 6).</b> Para cada objeto se calculan el factor de forma P²/A '
        '(<i>contourArea</i>, <i>arcLength</i>) y la <i>redondez</i>, definida como el cociente entre el área del objeto y el área de su '
        'círculo mínimo envolvente (<i>minEnclosingCircle</i>): vale ≈1 para un círculo y ≈0,64 para un cuadrado, con una separación '
        'mucho más clara que el factor de forma. Las 17 monedas tienen redondez entre 0,90 y 0,96 y los dos dados 0,64 y 0,65; '
        'el umbral usado es 0,85.'),
      figura('p1_A6_monedas_vs_dados.png', 'Separación por forma: monedas en verde (17) y dados en rojo (2). El contorno de los dados incluye '
             'parte de su sombra, lo que no afecta a la lectura posterior.', 11)]

E += [Paragraph('3.2 Etapa B: clasificación de monedas', h2),
      P('Para cada moneda se calculan tres atributos: el diámetro equivalente (a partir del área), la saturación HSV media en el '
        '<b>centro</b> (radio < 0,5) y la saturación media en el <b>anillo exterior</b> (radio entre 0,8 y 0,95). Estos atributos '
        'se agrupan con <i>cv2.kmeans</i> (k = 3, datos normalizados). La saturación permite separar el dorado del plateado y '
        'el anillo diferencia la moneda de 50 centavos (dorada entera) de la de 1 peso (centro dorado y anillo plateado).'),
      P('<b>Decisión sobre las monedas plateadas.</b> Las dos monedas plateadas (la del "10" y la de San Martín) son la misma '
        'denominación; un clasificador basado en el dibujo las separaría en dos clases. Como se pide clasificar por tipo de moneda, '
        'se clasifica por diámetro y color y no por el diseño, de modo que ambas caen juntas en la clase de 10 centavos. Los diámetros '
        'medidos (137 a 142 píxeles) confirman que son indistinguibles por tamaño.'),
      P('Los clusters se nombran con una regla física: el de anillo más saturado es 50 centavos; entre los otros dos, el de mayor '
        'diámetro es 1 peso y el restante 10 centavos.'),
      Table([['Clase', 'Diámetro (px)', 'Saturación centro', 'Saturación anillo', 'Cantidad'],
             ['10 centavos', '139', '36', '37', '9'],
             ['1 peso', '168', '127', '47', '5'],
             ['50 centavos', '182', '135', '135', '3']],
            colWidths=[3.4 * cm, 3 * cm, 3.4 * cm, 3.4 * cm, 2.4 * cm],
            style=TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1F3A5F')), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                              ('FONTSIZE', (0, 0), (-1, -1), 9.5), ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
                              ('GRID', (0, 0), (-1, -1), 0.4, colors.grey), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#EEF2F7')])])),
      Paragraph('Tabla 1. Centros de los tres clusters hallados por k-means (valores promedio) y cantidad de monedas de cada clase.', epigrafe),
      figura('p1_B_clasificacion_monedas.png', 'Resultado de la clasificación: 9 monedas de 10 centavos (azul), 3 de 50 centavos (amarillo) y 5 de '
             '1 peso (magenta). Total: 17 monedas, equivalente a $7,40.', 12)]

E += [Paragraph('3.3 Etapa C: lectura de los dados', h2),
      P('Se recorta cada dado con su caja delimitadora (Figura 8, izquierda) y se aplica Otsu sólo sobre los píxeles del dado para separar '
        'las caras claras de lo oscuro (puntos y sombras). Se erosiona la máscara del dado para no tomar su borde y se aplica una '
        'apertura de 3×3. Las zonas oscuras resultantes (centro de la figura) son candidatas a ser puntos.'),
      P('Para quedarse sólo con los puntos de la <b>cara superior</b> se filtran los candidatos por <b>circularidad</b> (4πA/P² ≥ 0,70) y '
        '<b>área relativa</b> al dado (entre 0,4% y 6%). Los puntos de las caras laterales aparecen como elipses (circularidad entre 0,33 y 0,62) y '
        'las sombras son regiones grandes e irregulares (área relativa 14% a 33%), de modo que ambos se descartan. Los puntos de la cara superior '
        'tienen circularidad de 0,88 a 0,91 y área relativa de 2,2%.'),
      figura('p1_C_dados_pips.png', 'Izquierda: dado recortado. Centro: zonas oscuras candidatas. Derecha: puntos aceptados (verde) y '
             'descartados (rojo). Dado 1: 5 puntos válidos; dado 2: 3 puntos válidos.', 14),
      figura('p1_C_valores_sobre_imagen.png', 'Valor de la cara superior sobre la imagen completa: 5 y 3 (suma 8).', 12)]

# ------------------------------------------------------------------ 4. Resultados
E += [Paragraph('4. Resultados', h1),
      Table([['Elemento', 'Resultado'],
             ['Objetos detectados', '19 (17 monedas + 2 dados)'],
             ['Monedas de 10 centavos', '9'], ['Monedas de 50 centavos', '3'], ['Monedas de 1 peso', '5'],
             ['Valor total de las monedas', '$7,40'],
             ['Dado 1 (izquierda, arriba)', 'cara superior = 5'], ['Dado 2 (derecha)', 'cara superior = 3']],
            colWidths=[7 * cm, 8 * cm],
            style=TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1F3A5F')), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                              ('GRID', (0, 0), (-1, -1), 0.4, colors.grey), ('FONTSIZE', (0, 0), (-1, -1), 10),
                              ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#EEF2F7')])])),
      Paragraph('Tabla 2. Resultados finales sobre monedas.jpg. Se verificaron contra un conteo manual hecho sobre la imagen.', epigrafe)]

# ------------------------------------------------------------------ 5. Conclusiones
E += [Paragraph('5. Conclusiones', h1),
      B('La <b>corrección del fondo</b> fue el paso decisivo: estimar el fondo con una mediana grande y trabajar con la distancia de color '
        'transformó un problema sin umbral global en uno resuelto con Otsu. Un primer intento con una ventana de mediana menor que el '
        'diámetro de las monedas falló porque el "fondo" estimado copiaba las monedas plateadas.'),
      B('El umbral de Otsu puro dejaba bordes abiertos y un umbral demasiado bajo (50% de Otsu) fusionaba objetos con sus sombras; el '
        '70% de Otsu seguido de cierre, relleno de huecos y apertura fue el compromiso que separa correctamente los 19 objetos.'),
      B('El factor de forma sólo no distingue bien un cuadrado de un círculo ruidoso; la <b>redondez</b> respecto del círculo mínimo '
        'envolvente da una separación clara (0,90-0,96 contra 0,64-0,65).'),
      B('Clasificar por <b>valor</b> (diámetro y color) y no por apariencia resolvió el caso de las dos monedas plateadas de 10 centavos '
        'y es más robusto que usar descriptores del dibujo.'),
      B('Contar los puntos de los dados exige separar la cara superior de las laterales; el filtro por circularidad y área lo logró '
        'usando la deformación por perspectiva como discriminante.'),
      B('<b>Limitaciones:</b> los umbrales (factor de Otsu, redondez, circularidad y área de los puntos) se calibraron sobre esta imagen y '
        'no se probaron en otras fotos; la regla que nombra los clusters supone que hay monedas de las tres clases; y un dado con un '
        'ángulo de visión muy distinto podría confundir la cara superior con una lateral.')]

doc = SimpleDocTemplate(SALIDA, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title='TP2 PDI 2026 - Problema 1', author=', '.join(INTEGRANTES) or 'TUIA PDI')
doc.build(E, onFirstPage=lambda c, d: None, onLaterPages=pie)
print('PDF generado:', SALIDA)
