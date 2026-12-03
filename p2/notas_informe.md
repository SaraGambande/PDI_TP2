# Notas para el informe - Problema 2 (problemas encontrados y como se resolvieron)

Restriccion de trabajo: solo funciones vistas en el material de la catedra (U1-U7) y, donde se pueda, sin umbrales fijos.

1. **Patente muy chica y escena muy variada**: la placa ocupa ~70x25 px en imagenes de 640x360, con autos de distintos colores, piso de adoquines, postes y sombras. Un umbral global (Otsu sobre grises) se ajusta al auto y al piso y no a la placa: en 5 de las 12 imagenes no aparece ninguna fila de 6 caracteres (A1). En las otras 7 si aparece, pero el metodo tiene que andar en todas.
2. **Primer intento fallido: umbral adaptativo** (`cv2.adaptiveThreshold`). Encontraba la mayoria de los caracteres, pero **no es una funcion del material de la catedra** y se descarto.
3. **Segundo intento fallido: top-hat + Otsu** (umbralado local de la U3 con T(x,y) = apertura + T0). Los caracteres quedan pegados al marco blanco de la placa (el marco tambien es un objeto claro y fino) y no se separan como componentes.
4. **Tercer intento fallido: black-hat manual + Otsu** (clausura - imagen, para resaltar el rectangulo negro de la placa y contar los caracteres como huecos con `findContours`/RETR_CCOMP). Funcionaba en 9 de 12, pero el resultado dependia del tamano del elemento estructural (13, 15, 17 o 21 daban resultados distintos) y fallaba en img02 (caracteres abiertos hacia el borde de la banda negra) e img12.
5. **Solucion: barrido de umbrales + votacion.** Se binariza con TODOS los niveles de gris de la imagen (`np.unique`), en cada binarizacion se buscan componentes con forma de caracter (relacion alto/ancho, U7) y se agrupan si tienen la misma altura, estan en la misma linea y estan cerca (todo relativo a la altura del caracter). Un grupo de 6 es un voto para ese lugar. La placa es el lugar con mas votos (idea de la votacion de Hough, U3). Resultado (version final): un unico lugar candidato en las 12 imagenes, asi que la votacion no tuvo que desempatar. En una prueba intermedia (con otros filtros) aparecio en img01 un lugar falso con 1 voto contra 38 de la placa: la votacion es la que protege contra esos casos.
   - El umbral NO se fija: lo elige el criterio de "6 caracteres alineados". Para la parte B se usa el umbral del medio de los que votaron (la binarizacion mas estable para esa placa).
6. **Relacion de aspecto**: la pista de la catedra dice alto/ancho ~1.5-3.0. Con eso falla img03: la placa esta inclinada y la "M" da ~1.1. Se amplio a 1.0-3.5 (el "1" es angosto y supera 3). Con este rango no hace falta altura minima.
7. **Otsu dentro de la placa no sirve para la parte B**: en la franja de los caracteres se pegan al marco o se cortan (en 8 de 12 no salen 6 caracteres). Se usa el umbral elegido por votacion.
8. **Restos del marco en el recorte (img05)**: al recortar, el marco cortado toca el borde del recorte y un pedazo se encadenaba con la "F" (7 caracteres). Se elimina con `imclearborder` (reconstruccion morfologica, codigo de la U6): los caracteres no tocan el borde gracias a los margenes.
9. **Bug de conectividad durante la exploracion**: en los experimentos se paso `4` como segundo argumento posicional de `connectedComponentsWithStats`, que en realidad es el array de salida `labels`, asi que se usaba conectividad 8 sin saberlo. Con conectividad 4 img03 fallaba; con 8 funciona. El script usa `connectivity=8` explicito.

## Resultados (12 imagenes)
- Placa detectada en 12/12; 6 caracteres separados en 2 grupos de 3 en 12/12.
- Votos de la placa elegida: entre 5 (img03) y 85 (img05). Umbral elegido entre 90 y 164 segun la imagen.
- Figuras en `informe_figuras/`: `p2_imgXX_A_placa.png` (A1-A4), `p2_imgXX_B_caracteres.png` (B1-B3) y `p2_resumen.png`.

## Limitaciones
- img03 (placa inclinada): la "D" queda unida a un resto del marco inferior; se cuenta bien pero el recorte del caracter no es limpio. Es la imagen con menos votos (5).
- img11 tiene pocos votos (8): poco margen.
- Constantes fijas que no son umbrales de intensidad (no se encontro forma de calcularlas desde la imagen): rango de relacion de aspecto (1.0-3.5), tolerancias de agrupamiento (0.25, 0.5 y 1.5 alturas de caracter), 6 caracteres por patente, margenes para pasar de los caracteres a la placa (0.7, 0.5 y 0.4 alturas).
- Supone patentes del formato viejo (3 letras + 3 numeros, caracteres blancos sobre fondo negro). Una patente Mercosur (7 caracteres, fondo blanco) no se detectaria.
- Costo: ~250 binarizaciones por imagen (~0.1 s cada imagen a 640x360).
