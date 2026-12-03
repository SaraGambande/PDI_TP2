# TP2 Procesamiento de Imágenes I

Integrantes: Federico Aguirre, Sara Gambandé y Fabrizio Paladini

- Problema 1 (monedas y dados): `p1/problema1.py`
- Problema 2 (patentes): `p2/problema2.py`
- Informe: `informe/Informe_TP2_PDI.pdf`

## Versiones

- Python 3.14
- opencv-python 5.1.0
- numpy 2.5.5
- matplotlib 3.11.2

Para instalar las librerías:

```
pip install opencv-python==5.1.0.95 numpy==2.5.5 matplotlib==3.11.2
```

## Imágenes

Las imágenes no están en el repositorio. Hay que crear la carpeta `info/img/` dentro del repositorio y copiar ahí `monedas.jpg` y las imágenes `img01.png` a `img12.png`.

## Cómo correrlo

Desde la carpeta del repositorio:

```
python p1/problema1.py
python p2/problema2.py
```

Cada script muestra una figura por etapa. Hay que cerrar cada ventana para que siga. Las figuras también se guardan en la carpeta `informe_figuras` de cada problema.

El Problema 2 abre 25 ventanas. Para ver solo el resumen, poner `MOSTRAR_CADA_IMAGEN = False` al principio del script.
