# TP2 – Procesamiento de Imágenes I (TUIA – UNR, 2026)

Resolución del Trabajo Práctico N° 2:

- **Problema 1: Detección y clasificación de monedas y dados** (`p1/problema1.py`)
- **Problema 2: Detección de patentes** (`p2/problema2.py`)

El informe completo, con el análisis y los resultados, está en [`informe/Informe_TP2_PDI.pdf`](informe/Informe_TP2_PDI.pdf).

## Integrantes

- Aguirre, Federico
- Gambandé, Sara
- Paladini, Fabrizio

## Requisitos

Versiones con las que se desarrolló y probó el trabajo:

| Software | Versión |
|---|---|
| Python | 3.14.7 |
| opencv-python | 5.1.0 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| reportlab (solo para regenerar el informe) | 5.1.3 |

Instalación en un entorno virtual:

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install opencv-python==5.1.0.95 numpy==2.5.5 matplotlib==3.11.2 reportlab==5.1.3
```

## Estructura

```
.
├── README.md
├── p1/
│   ├── problema1.py              # Problema 1
│   ├── notas_informe.md          # problemas encontrados y cómo se resolvieron
│   └── informe_figuras/          # figuras de cada etapa (las genera el script)
├── p2/
│   ├── problema2.py              # Problema 2
│   ├── notas_informe.md
│   └── informe_figuras/
└── informe/
    ├── generar_informe.py        # arma el PDF del informe
    └── Informe_TP2_PDI.pdf       # informe
```

## Imágenes de entrada

Las imágenes de entrada no se incluyen en el repositorio. Son las provistas por la cátedra y, antes de ejecutar los scripts, hay que copiarlas en la carpeta `info/img/` (crearla en la raíz del repositorio) con estos nombres:

- Problema 1: `monedas.jpg`
- Problema 2: `img01.png` a `img12.png`

## Ejecución

Los scripts arman las rutas a partir de su propia ubicación, así que se pueden ejecutar desde cualquier carpeta.

### Problema 1

```bash
python p1/problema1.py
```

Muestra una figura por cada etapa (segmentación A1 a A6, clasificación de monedas B y lectura de los dados C); hay que cerrar cada ventana para que siga. Imprime los umbrales calculados y el conteo final: cantidad de monedas de cada tipo, monto total y valor de cada dado. Las figuras se guardan en `p1/informe_figuras/`.

### Problema 2

```bash
python p2/problema2.py
```

Procesa las 12 imágenes. Por cada una muestra dos figuras (A: detección de la placa; B: segmentación de los caracteres) e imprime los resultados de cada etapa; al final muestra una figura resumen con las 12 placas. Son 25 ventanas: para ver solo el resumen, poner `MOSTRAR_CADA_IMAGEN = False` al principio del script (las figuras se guardan igual en `p2/informe_figuras/`).

### Informe

```bash
python informe/generar_informe.py
```

Regenera `informe/Informe_TP2_PDI.pdf` a partir de las figuras. Hay que correr antes los scripts de los problemas.
