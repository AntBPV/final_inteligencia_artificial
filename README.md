# Sistema de deteccion y conteo de personas

Proyecto academico de inteligencia artificial para detectar personas en video o
camara web, seguirlas a lo largo de los fotogramas y contar entradas y salidas.

Este repositorio esta preparado para desarrollar el proyecto por fases. La fase 1
corresponde a la deteccion base de personas mediante una CNN y la fase 2 integra
seguimiento temporal.

## Procesamiento de imagenes

Una sola imagen se puede procesar y guardar sin texto de conteo:

```bash
python main.py --source resources\count-people.jpg --output results\result.jpg
```

Para procesar todas las imagenes soportadas de una carpeta:

```bash
python main.py --source resources --output results\imagenes
```

Las detecciones tambien pueden exportarse en formato COCO para una imagen o para
una carpeta completa:

```bash
python main.py --source resources\count-people.jpg --output results\result.jpg --coco results\coco.json
python main.py --source resources --output results\imagenes --coco results\coco.json
```

## Estado actual

- Entorno virtual preparado en `.env`.
- Estructura inicial creada para deteccion, seguimiento, conteo, almacenamiento,
  analisis y visualizacion.
- Dependencias principales instaladas.
- Deteccion funcional mediante YOLO.
- Seguimiento integrado mediante ByteTrack o BoT-SORT.

## Tecnologias seleccionadas

| Tecnologia | Razon de uso |
|---|---|
| Python | Permite integrar vision por computador, modelos de aprendizaje profundo y utilidades cientificas. |
| Ultralytics y YOLO | Facilitan la deteccion de objetos mediante una CNN preentrenada y una interfaz sencilla. |
| PyTorch | Motor de tensor y aprendizaje profundo utilizado por los modelos de Ultralytics. |
| OpenCV | Captura fotogramas de archivos y camaras web y permite dibujar resultados. |
| NumPy | Representa imagenes y coordenadas como arreglos numericos eficientes. |
| Pandas | Preparara la consulta y presentacion de estadisticas historicas. |
| Streamlit | Permitira crear posteriormente una interfaz grafica de demostracion. |
| pytest | Permitira verificar con pruebas automatizadas las reglas de deteccion y conteo. |

## Metodologia aplicada

Este proyecto utiliza una metodología aplicada, experimental e incremental para
visión por computador. No emplea Scrum, Kanban u otro marco ágil formal. Las fases
funcionan como una secuencia académica de construcción y validación.

El flujo metodológico es:

```text
definir el problema
  -> seleccionar el modelo YOLO preentrenado
  -> ejecutar detección por fotograma
  -> asociar detecciones a track IDs
  -> detectar cruces de una línea virtual
  -> persistir eventos en SQLite
  -> clasificar consultas con un transformer
  -> consultar datos reales y retroalimentar al usuario
  -> probar y medir rendimiento
```

### Modelo de inteligencia artificial

El proyecto combina dos componentes de aprendizaje profundo:

- **YOLO**, una CNN preentrenada utilizada para detección de personas.
- **TransformerEncoder de PyTorch**, utilizado para clasificar la intención del
  asistente y aportar retroalimentación sobre la consulta.

No se entrenan redes desde cero ni se realiza reconocimiento facial. El YOLO
proporciona detecciones visuales y el transformer interpreta expresiones en español
para decidir qué dato estadístico debe consultar.

### Transferencia de aprendizaje

YOLO utiliza pesos preentrenados sobre un conjunto general de objetos. Por tanto,
el proyecto aplica **transfer learning** sin ajustar los pesos a un dataset propio.
Esto permite el reconocimiento inmediato de personas y reduce el costo de
recolección y etiquetado.

El transformer del asistente se entrena localmente con frases sintéticas de ejemplo.
Su salida no contiene resultados numéricos: solamente identifica una intención.
Los valores se obtienen de SQLite para evitar alucinaciones estadísticas.

### Inferencia y seguimiento

Cada fotograma pasa por:

1. ejecución de YOLO;
2. filtrado de la clase `person`;
3. filtrado por confianza;
4. asociación temporal con ByteTrack o BoT-SORT;
5. asignación de un track ID temporal;
6. dibujo de cuadros y trayectorias.

El ID no representa una identidad real. Puede cambiar si el tracker pierde o
confunde una pista debido a oclusión, movimiento, iluminación o solapamiento.

### Conteo y persistencia

Se calcula el lado de una persona respecto de una línea virtual. Cuando el punto
central cambia de lado durante varios fotogramas consecutivos, se registra entrada
o salida. La ocupación se obtiene como entradas menos salidas, limitada a cero.

Los eventos se conservan en SQLite con fecha, ID temporal, tipo de evento y
ocupación resultante.

### Asistente con transformer

La arquitectura del asistente es:

```text
Consulta
  -> TransformerEncoder
  -> intención + confianza
  -> consulta SQL controlada
  -> resultado de SQLite
  -> respuesta y retroalimentación
```

Las intenciones incluyen ocupación actual, entradas hoy, salidas hoy, ocupación
máxima, última hora y resumen diario. Si la confianza es baja, el sistema solicita
reformular la consulta en lugar de generar una respuesta insegura.

### Evaluación

Se evaluaron por separado detección, seguimiento, conteo, persistencia, interfaz,
dispositivo de ejecución y respuesta del asistente. Las pruebas incluyen casos
deterministas de cruces, ocupación, exportación CSV y clasificación de intención.
Los videos conocidos permiten observación visual de errores y seguimiento.

Las métricas utilizadas incluyen FPS, latencia, precisión visual, recall observado,
intercambio de IDs, entradas, salidas y ocupación máxima.

## Conceptos clave

### Vision por computador

Es el area de inteligencia artificial que permite analizar contenido visual como
imagenes y fotogramas de video. En este proyecto cada fotograma es una imagen que
se entrega al modelo para identificar personas.

### Red neuronal convolucional

Una CNN es una red que aprende patrones visuales como bordes, texturas y formas.
Sus capas convolucionales producen mapas de caracteristicas y permiten reconocer
objetos en posiciones diferentes dentro de una imagen.

No estamos entrenando una CNN desde cero. Usaremos un modelo preentrenado:
aprendio previamente sobre un conjunto grande de imagenes y ya puede detectar
diversas clases, incluida `person`.

### YOLO

YOLO significa *You Only Look Once*. Es una familia de detectores que analiza una
imagen y produce directamente las clases y posiciones de los objetos.

YOLO suele utilizar un modelo pequeno para pruebas rapidas. En este proyecto se
evaluara inicialmente un modelo nano, que ofrece un compromiso razonable entre
velocidad y uso de recursos. Puede reemplazarse por un modelo mas grande si se
requiere mayor precision y el equipo puede procesarlo.

### Deteccion y cuadro delimitador

Una deteccion consiste en:

- una clase, por ejemplo `person`;
- un cuadro delimitador o *bounding box*;
- una puntuacion de confianza;
- opcionalmente, coordenadas de seguimiento en fases posteriores.

Cada cuadro puede representarse como `x1, y1, x2, y2`, donde las coordenadas indican
los bordes izquierdo, superior, derecho e inferior.

### Confianza

La confianza es una probabilidad aproximada de que una deteccion corresponda a la
clase indicada. El umbral reduce las detecciones dudosas, pero no garantiza que todas
las personas sean encontradas. Un umbral alto disminuye falsos positivos y puede
perder personas; un umbral bajo encuentra mas candidatos y puede aumentar falsos
positivos.

### Supresion de detecciones duplicadas

NMS, o supresion no maxima, elimina cuadros superpuestos que representan el mismo
objeto. Conserva principalmente el cuadro con mayor confianza. YOLO aplica esta
logica dentro de su proceso de inferencia.

### Inferencia

Inferencia es el proceso de entregar una imagen ya preparada a un modelo entrenado
para obtener predicciones. El proyecto utilizara inferencia; no realizara
entrenamiento desde cero en la fase inicial.

### Modelos preentrenados y clases

Un modelo preentrenado contiene pesos aprendidos durante su entrenamiento. Los
pesos son numeros que ajustan el comportamiento de las neuronas. Los modelos usados
por Ultralytics suelen incluir clases basadas en datasets como COCO, donde
`person` corresponde a personas.

Los pesos pueden descargarse la primera vez que se ejecuta el modelo. Conviene
guardar el archivo de pesos fuera del control de versiones y no confundirlo con
codigo fuente.

### Fotograma

Un fotograma es una imagen individual dentro de un video. Los videos se procesan
como una secuencia de fotogramas. La tasa de fotogramas por segundo, o FPS, indica
cuantas imagenes se presentan cada segundo.

Para una webcam, OpenCV obtiene un fotograma mediante `VideoCapture`. Para un
archivo MP4, el proceso utiliza el mismo flujo de lectura: abrir el archivo, leer
un fotograma y procesarlo hasta finalizar.

### CPU y GPU

CPU significa unidad central de procesamiento. Es compatible con la mayoría de
equipos y puede ejecutar el sistema, aunque con menor velocidad.

GPU significa unidad de procesamiento grafico. Puede acelerar el calculo tensorial
mediante procesamiento paralelo. CUDA es la plataforma NVIDIA que permite
aprovecharla en muchos equipos compatibles. GPU es opcional; el sistema debe
funcionar con CPU.

### Precision y recall

En una evaluacion formal:

- precision mide cuantas detecciones positivas fueron correctas;
- recall mide cuantas personas reales fueron detectadas;
- F1 combina precision y recall en una sola medida.

Una demostracion visual no sustituye una evaluacion con etiquetas conocidas, pero
permite identificar problemas visibles como oclusiones, iluminacion deficiente y
personas fuera del encuadre.

### Limitaciones

Un detector no garantiza exactitud perfecta. Puede fallar ante:

- oclusion parcial;
- poca iluminacion;
- personas muy pequenas o lejos de la camara;
- movimiento rapido;
- poses poco habituales;
- fondos visualmente complejos;
- cambios de resolucion o angulo.

El seguimiento puede verse afectado por estas limitaciones, especialmente por
oclusiones, cambios de identidad y trayectorias fragmentadas.

## Conceptos técnicos para estudiar

Estos nombres forman el vocabulario necesario para explicar y evaluar el sistema.
Las explicaciones se mantienen breves; cada concepto puede estudiarse de forma
individual en documentación académica o técnica.

### Fase 1: detección

- Tensor, tensor multidimensional y batch.
- Convolución, kernel, stride, padding y receptive field.
- Feature maps y extracción jerárquica de características.
- Mecanismos de activación: ReLU y funciones de activación.
- Pooling y preservacion espacial.
- Backpropagation y descenso de gradiente.
- Transfer learning y fine-tuning.
- Arquitectura CNN y capa backbone.
- Neck o capas de fusion multiescala.
- Detection head o cabeza de detección.
- Anchor-free detection.
- IoU, Intersection over Union.
- NMS y threshold de confianza.
- Class y objectness score.
- One-stage detector y YOLO.
- COCO dataset y taxonomía de clases.
- Entrenamiento, validación, inferencia y generalización.
- Overfitting y underfitting.
- Precision, recall, F1-score y mean Average Precision.
- Matriz de confusión y curvas Precision-Recall.
- Resolución de entrada, batch size y latencia.

### Fase 2: seguimiento

- Multi-object tracking o MOT.
- Object tracking y data association.
- Track ID y identidad temporal.
- Detection-to-track association.
- Bounding box, estado cinemático y punto de observación.
- IoU matching.
- Re-identification o Re-ID.
- Motion model y Kalman filter.
- Predicción y actualización de estado.
- Filter gain, incertidumbre y matriz de covarianza.
- Hungarian algorithm.
- Greedy matching.
- Cost matrix o matriz de costes.
- Similarity score y apareamiento global.
- Track lifecycle: nuevo, activo, perdido y eliminado.
- Track confirmation y unconfirmed track.
- Tracklet.
- Occlusion handling.
- Identity switch.
- Fragmentation de trayectoria.
- ByteTrack y sus detecciones de baja y alta confianza.
- BoT-SORT y asociación basada en movimiento y apariencia.
- State estimation con filtro de Kalman.
- Persistent tracking.
- Batch temporal y consistencia entre fotogramas.
- FPS, frame-to-frame latency y throughput.
- HOTA, MOTA, IDF1 y CLEAR MOT.
- Multi-object tracking accuracy y fragmentos de identidad.

### Conceptos adicionales según el avance

- Geometría de líneas y coordenadas normalizadas.
- Interpolación y detección de cruces.
- State machine o máquina de estados.
- Persistencia con SQLite y consultas SQL.
- Series temporales y agregaciones.
- Rule-based system y procesamiento de lenguaje natural básico.
- API, interfaz CLI y arquitectura por módulos.
- Pruebas unitarias, integración y evaluación funcional.
- Reproducibilidad y fijado de versiones.
- Privacidad desde el diseño y minimización de datos.

### Conceptos de persistencia y estadisticas

- SQLite y base de datos relacional.
- Esquema, tabla, fila, columna y clave primaria.
- Constraints o restricciones de integridad.
- Índices y consultas con filtros temporales.
- Transacción, commit y rollback.
- SQL DML y SQL de agregación.
- COUNT, MAX, GROUP BY y ORDER BY.
- Series temporales e ISO 8601.
- Zona horaria y diferencia UTC/local.
- Sesión o batch ID.
- Persistencia de eventos frente a persistencia de estados.
- Exportación CSV.
- Consultas locales sin servicios externos.
- Transformer aplicado a clasificación de intención.
- Atención, embeddings de caracteres y codificación posicional.
- Retroalimentación basada en intención y confianza.

## Arquitectura actual

```text
detection/      carga y ejecuta el modelo CNN
tracking/       asignara identificadores temporales
counting/       detectara cruces y actualizara ocupacion
analytics/      consultara y resumira estadisticas
storage/        persistira eventos locales
visualization/  dibujara detecciones sobre los fotogramas
docs/           contiene la documentacion ampliada del proyecto
```

Cada modulo debe tener una responsabilidad clara. La deteccion no debe mezclar
codigo de entrada/salida, persistencia o interfaz, lo que facilita pruebas y
modificaciones posteriores.

## Preparacion del entorno

El entorno virtual creado usa el nombre `.env`. Desde la raiz del repositorio:

```powershell
.\.env\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

El entorno actualmente probado usa Python 3.14.3. Las versiones previstas
inicialmente eran Python 3.11 o 3.12; para reproducibilidad academica se recomienda
registrar aqui la version final utilizada despues de completar la instalacion.

Si PowerShell impide activar el entorno, puede habilitarse temporalmente la ejecucion
de scripts para el usuario:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

## Dependencias

Las dependencias principales estan fijadas en [requirements.txt](requirements.txt):

- `ultralytics`: carga e inferencia de YOLO;
- `torch` y `torchvision`: ejecucion del modelo;
- `opencv-python`: lectura y visualizacion de video;
- `numpy`: operaciones con imagenes y coordenadas;
- `pandas`: estructuras de datos para estadisticas;
- `streamlit`: interfaz opcional posterior;
- `pytest`: pruebas automatizadas.

Las versiones transitorias o auxiliares instaladas por pip no requieren ser copiadas
de forma manual a `requirements.txt` si pip las instala como dependencias.

## Planeacion de la fase 1

La fase 1 debe demostrar:

1. carga del modelo preentrenado;
2. lectura de imagen, video o camara;
3. ejecucion de inferencia;
4. filtrado de detecciones a la clase `person`;
5. dibujo de cuadros delimitadores;
6. visualizacion de la confianza;
7. procesamiento estable de varios fotogramas.

La prueba inicial puede realizarse con una imagen antes de utilizar video o la
camara. Esto facilita separar errores del modelo de errores de entrada/salida.

## Ejecutar la demostracion base

Activar el entorno y ejecutar desde la raiz del proyecto:

```powershell
.\.env\Scripts\Activate.ps1
python main.py
```

Por defecto se utiliza la webcam. Para detener la ventana se debe presionar `q`
o la tecla `Esc`.

Procesar un video:

```powershell
python main.py --source data/videos/prueba.mp4
```

Procesar una imagen y guardar el resultado:

```powershell
python main.py --source ruta/a/imagen.jpg --output data/resultados/deteccion.jpg
```

Opciones disponibles:

```text
--model yolo11n.pt   Modelo YOLO preentrenado
--conf 0.35          Umbral de confianza
--device cpu         Dispositivo de inferencia
--source 0           Indice explicito de la webcam
--track              Activa el seguimiento integrado
--tracker            tracking/bytetrack_stable.yaml o tracking/botsort_stable.yaml
--trajectory 30      Numero maximo de puntos por trayectoria
```

## Ejecutar la fase 2: seguimiento

Con ByteTrack:

```powershell
python main.py --source data/videos/prueba.mp4 --track --tracker tracking/bytetrack_stable.yaml
```

Con BoT-SORT:

```powershell
python main.py --track --tracker tracking/botsort_stable.yaml
```

La segunda opcion utiliza la webcam. Cada persona mostrada conserva un `ID` temporal
entre fotogramas y tambien se dibuja su trayectoria reciente. El identificador no
representa una identidad personal y puede reiniciarse al cambiar de video, camara
o reiniciar el programa.

Configuracion conservadora aplicada:

- umbral predeterminado elevado a `0.35`;
- las pistas deben confirmar una detección antes de recibir nuevo ID;
- asociaciones conservan hasta `90` fotogramas;
- se eliminan cuadros con solapamiento IoU mayor a `0.50`;
- el código ya no reasigna IDs mediante heurísticas propias;
- el número mostrado corresponde al ID entregado por ByteTrack o BoT-SORT;
- si una persona desaparece, desaparece el cuadro hasta que reaparezca.

No se recomienda usar `--conf` menor a `0.30` en escenas públicas. Un umbral
demasiado bajo introduce detecciones parciales y frecuentemente genera IDs falsos.

## Ejecutar la fase 3: conteo

El conteo se activa junto con el seguimiento:

```powershell
python main.py --source data/videos/prueba.mp4 --track --count
```

La línea predeterminada atraviesa horizontalmente el fotograma al 50 % de altura.
Puede configurarse mediante coordenadas normalizadas:

```powershell
python main.py --track --count --line-x1 0.20 --line-y1 0.50 --line-x2 0.80 --line-y2 0.50
```

Opciones adicionales:

```text
--count               Activa el contador
--line-x1 0.0         Coordenada X del primer punto
--line-y1 0.5         Coordenada Y del primer punto
--line-x2 1.0         Coordenada X del segundo punto
--line-y2 0.5         Coordenada Y del segundo punto
--confirmation 3      Fotogramas necesarios para confirmar el cruce
--line-margin 8       Distancia minima alrededor de la linea
--reverse-direction   Intercambia entrada y salida
```

### Conceptos de la fase 3

- Punto de observación: parte del cuadro utilizada para representar el movimiento.
- Signed distance: distancia con signo respecto de una recta.
- Cruce de línea: cambio de lado para una persona rastreada.
- Hysteresis: zona o confirmacion temporal que evita alternancias rápidas.
- State machine: estado almacenado por cada track ID.
- Double counting: registro repetido del mismo cruce.
- Ocupación: entradas menos salidas, limitada para no ser negativa.
- Coordenadas normalizadas: posiciones relativas al ancho y alto del fotograma.

## Ejecutar la fase 4: persistencia y estadísticas

Cada cruce puede guardarse automáticamente en SQLite. Por defecto la base se
crea en `data/occupancy.sqlite3`:

```powershell
python main.py --source data/videos/prueba.mp4 --track --count --database data/occupancy.sqlite3
```

Consultar el resumen del dia:

```powershell
python main.py --stats
```

Consultar una estadistica con el asistente local:

```powershell
python main.py --ask "cuantas personas hay ahora"
python main.py --ask "cuantas entradas hubo hoy"
python main.py --ask "cuantas salidas hubo hoy"
python main.py --ask "cual fue la ocupacion maxima"
python main.py --ask "muestra el total de la ultima hora"
```

Abrir el asistente interactivo:

```powershell
python main.py --interactive
```

Exportar todos los eventos a CSV:

```powershell
python main.py --export data/resultados/eventos.csv
```

La tabla `count_events` conserva fecha ISO, identificador temporal del track,
tipo de evento y ocupacion resultante. La base SQLite y el directorio `data/`
se excluyen del control de versiones.

## Ejecutar la fase 5: panel interactivo

Iniciar Streamlit desde la raiz del proyecto:

```powershell
.\.env\Scripts\Activate.ps1
python -m streamlit run app.py
```

El navegador muestra:

- video procesado con IDs, trayectorias y línea;
- ocupación actual;
- entradas y salidas de la sesión;
- FPS aproximado;
- últimos eventos;
- tabla persistida en SQLite;
- estadísticas del día;
- asistente local para consultas simples.

La demostración puede usar un archivo MP4 o la cámara web. Antes de ejecutar
una cámara real se debe contar con autorización y avisar a las personas presentes.

Opciones visuales de prueba:

1. seleccionar `people-walking.mp4` o `people-seoul.mp4`;
2. mantener el umbral entre `0.35` y `0.40`;
3. comenzar con resolución `416` y confirmar que la precisión sigue siendo suficiente;
4. ajustar la línea cerca de la zona real de entrada/salida;
5. comenzar con confirmación de `3` fotogramas;
6. iniciar la demostración y observar ocupación y eventos;
7. detenerla al finalizar para cerrar correctamente la fuente.

## Ejecutar la fase 6: pruebas y entrega

Ejecutar todas las pruebas:

```powershell
python -m pytest -q
```

Medir el rendimiento sobre un video conocido:

```powershell
python benchmark.py resources/people-walking.mp4 --frames 300 --imgsz 640 --device cpu
```

Comparar resoluciones sin cambiar el código:

```powershell
python benchmark.py resources/people-walking.mp4 --frames 300 --imgsz 512 --device cpu
python benchmark.py resources/people-walking.mp4 --frames 300 --imgsz 416 --device cpu
python benchmark.py resources/people-walking.mp4 --frames 300 --imgsz 320 --device cpu
```

Consultar dispositivos reconocidos:

```powershell
python main.py --device-status
```

### Rendimiento y aceleracion AMD

El entorno actual usa `torch 2.15.0+cpu` y confirma que CUDA no está disponible.
Por lo tanto, el bajo FPS observado con el modelo y el seguimiento activos se debe
principalmente a ejecución mediante CPU, además del trabajo adicional de Streamlit,
dibujo de trayectorias y actualizaciones de SQLite.

La GPU AMD no puede acelerarse mediante CUDA, porque CUDA pertenece al ecosistema
NVIDIA. Tampoco conviene instalar paquetes CUDA o cambiar versiones en la fase final
si todavía no están probados.

Opciones compatibles a evaluar con AMD:

- **OpenVINO:** alternativa principal para muchos equipos Intel/AMD. Puede acelerar
  inferencia por CPU, GPU integrada o aceleradores compatibles.
- **DirectML:** alternativa para AMD mediante Windows. Requiere una instalación
  separada de `torch-directml` y normalmente Python 3.11 o 3.12.
- **ROCm:** opción Linux principalmente; el soporte directo en Windows puede ser
  limitado según modelo y distribución.

Para no romper el entorno actual se recomienda ignorar DirectML temporalmente.
El entorno ya contiene opciones `dml` y `openvino`, pero muestran una validación
clara si los paquetes o la GPU no están disponibles.

Instalación opcional de OpenVINO:

```powershell
python -m pip install openvino
```

La aceleración AMD debe medirse con benchmark antes de declararla estable. Si
OpenVINO no mejora la velocidad, se mantiene CPU como modo reproducible.

### Conceptos de fase 6

- Benchmark y baseline.
- FPS, throughput y latencia.
- Latencia media y percentil p95.
- Resolución de inferencia y trade-off precisión-rendimiento.
- CPU-bound y GPU-bound.
- Pipeline bottleneck.
- Warm-up y caché JIT.
- Batch size y inferencia por fotograma.
- Frame skipping y procesamiento asincrónico.
- Profiling de CPU y GPU.
- Reproducibilidad de pruebas.
- Evidencia académica con video conocido.

La primera ejecucion descarga `yolo11n.pt` automaticamente. El archivo de pesos
se excluye del control de versiones por `.gitignore`.

Ejecutar las pruebas de esta fase:

```powershell
python -m pytest -q
```

## Privacidad y uso academico

El proyecto no utilizara reconocimiento facial ni identificacion nominal. La fase
inicial almacenara solamente resultados visuales temporales. Antes de usar una
camara real se debe contar con autorizacion y explicar el proposito de la captura.

No se deben publicar videos, imagenes o datos personales sin consentimiento. Las
pruebas deben usar material propio, de libre uso o personas que hayan autorizado
su participación.

## Documentacion relacionada

La division completa del proyecto, las fases y las estrategias de seguimiento se
encuentran en [docs/CONTEXTO_PROYECTO.md](docs/CONTEXTO_PROYECTO.md).
