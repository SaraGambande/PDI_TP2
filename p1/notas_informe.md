# Notas para el informe - Problema 1 (problemas encontrados y como se resolvieron)

1. **Fondo no uniforme** (gradiente oscuro izq./claro der.): un umbral global no sirve (histograma de A1). Se estima el fondo en Lab con una mediana grande sobre la imagen reducida 1/8 y se mide la distancia de color al fondo (A2).
   - Primer intento fallido: mediana de 101 px en gris sobre la imagen a 1/2: el diametro de la moneda (~150 px) es mayor que la ventana y el "fondo" copiaba la moneda; las monedas plateadas desaparecian.
2. **Bordes abiertos con Otsu**: Otsu (51) dejaba los bordes de varias monedas rotos y el relleno de huecos fallaba (solo 13-16 objetos). Con 0.5*Otsu se fusionaban objetos con sombras (un objeto de 71.000 px). Se uso 0.7*Otsu (=36) + cierre 15x15 + relleno por contorno externo + apertura: 19 objetos.
3. **Dado vs moneda**: el factor de forma por si solo (1/Fp: circulo 12.57, cuadrado 16) es poco discriminante con bordes ruidosos. Se uso la redondez A/area del circulo minimo envolvente (moneda >= 0.90, dado ~0.64).
4. **Dos disenos de moneda plateada de 10 c** ("10" y San Martin): misma denominacion. Decision D1: clasificar por diametro + color y no por dibujo. Resultado: ambas caen en 10 c (diametro ~137-142 px).
5. **Dorada vs bimetalica de 1 peso**: diametros distintos (182 vs 167 px a escala 1/2) y el anillo sirve de discriminante (50 c: dorada entera, S_anillo ~135; 1 peso: anillo plateado, S_anillo ~50). Se usa kmeans sobre [diametro, S_centro, S_anillo].
6. **Pips de caras laterales del dado**: aparecen como elipses y la sombra del dado queda como zona oscura grande. Se filtran por circularidad (>= 0.70) y area relativa (0.4%-6% del dado). Resultado: dado 1 = 5, dado 2 = 3.

## Resultados (monedas.jpg)
- Monedas: 17 (9 x 10 c, 3 x 50 c, 5 x 1 peso). Dados: 2, con valores 5 y 3.
- Figuras en `informe_figuras/`: A1..A6, B, C (dados, pips) y C (valores sobre la imagen).

## Limitaciones
- Umbrales (FACTOR_OTSU, UMBRAL_REDONDEZ, PIP_*) calibrados sobre esta imagen.
- La clasificacion nombra los clusters por reglas fisicas (anillo mas saturado = 50 c; entre el resto, el mayor = 1 peso).
