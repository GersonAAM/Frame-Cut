# framecut

Fast, cross-platform scene-cut detector. `framecut` analyzes a video, finds every
shot change and exports a single keyframe per scene, optionally with a JSON
report of every cut.

[English](#english) · [Español](#español)

---

## English

### Features

- Native Rust detection engine: HSV histogram distance + block SAD, combined
  into a weighted `scene_score` in `[0, 1]`.
- Gradual transition detection (`-s, --transition-sensitivity`) for fades and
  dissolves, waiting for the incoming shot to settle before picking a keyframe.
- Temporal cooldown (`--min-scene-len`) and flash suppression (`--flash-len`)
  against strobes, lightning and camera flashes.
- Sharpest-frame selection: the first *K* frames of each scene (or around
  `--keyframe-pos`) are compared by variance of the Laplacian, automatically
  stepping past leading black or featureless frames, with `--skip-blank` to drop
  all-black holds altogether.
- Two-pass bounded-memory pipeline: streaming detection on a tiny stream (320 px
  wide by default) without buffering per-frame tables for the whole video, then
  full-resolution extraction of just the frames that are exported.
- Exact timestamps for variable frame-rate video, read from FFmpeg's
  `showinfo` filter.
- Parallel feature computation and parallel extraction/encoding with `rayon`.
- `jpg`, `png` and `webp` output; JSON, CSV (`--csv`), CMX 3600 EDL timelines
  (`--edl`), tiled contact sheets (`--contact-sheet`), interactive HTML reports
  (`--html`), and per-scene video clip splitting (`--split-video`).
- No FFmpeg libraries are linked: `ffmpeg`/`ffprobe` run as subprocesses, so
  the build is a plain `cargo build` on Linux and Windows.

### Requirements

- Rust 1.80 or newer (`rustup` recommended).
- FFmpeg 5.1 or newer (`ffmpeg` and `ffprobe`) on the `PATH`, or passed with
  `--ffmpeg` / `--ffprobe` (env `FRAMECUT_FFMPEG` / `FRAMECUT_FFPROBE`).
- A C compiler for the default `webp-lossy` feature (libwebp is compiled from
  source by the `cc` crate). On Windows the MSVC build tools that Rust already
  requires are enough. Build with `--no-default-features --features cli` to skip it; WebP
  output is then lossless.

### Building

**Linux**

```bash
# FFmpeg: Debian/Ubuntu: sudo apt install ffmpeg
#         Fedora:        sudo dnf install ffmpeg
#         Arch:          sudo pacman -S ffmpeg
cargo build --release
./target/release/framecut --help
```

**Windows (PowerShell)**

```powershell
# Rust: https://rustup.rs (MSVC toolchain, installs the Visual Studio build tools)
# FFmpeg, any of:
winget install Gyan.FFmpeg
# choco install ffmpeg
# scoop install ffmpeg
cargo build --release
.\target\release\framecut.exe --help
```

**Cross-compiling to Windows from Linux**

```bash
rustup target add x86_64-pc-windows-gnu
sudo apt install mingw-w64          # or: sudo dnf install mingw64-gcc
cargo build --release --target x86_64-pc-windows-gnu
```

Because FFmpeg is not linked, there are no system libraries to cross-build.
`ffmpeg.exe` only has to exist on the target machine. On Windows the
subprocesses are started with `CREATE_NO_WINDOW`, so no console windows pop up
when `framecut` is embedded in a GUI application.

Run the tests with `cargo test`.

### Usage

```bash
# Defaults: jpg, quality 90, threshold 0.32, transitions 0.5, min scene 0.5 s, output ./scenes
framecut -i movie.mp4

# WebP at quality 80, JSON report, hardware decoding
framecut -i movie.mkv -o frames -f webp -q 80 --json --hwaccel

# More sensitive cuts and dissolves, longer minimum scene, thumbnails at most 1280 px wide
framecut -i trailer.mov -o thumbs -t 0.25 -s 0.75 --min-scene-len 1.0 --max-width 1280

# Hard cuts only (disable fade/dissolve detection) and exact cut frame
framecut -i clip.mp4 -s 0 --sharpest-window 1

# Analyze only a specific time range (accepts seconds or [HH:]MM:SS[.mmm])
framecut -i movie.mp4 --start 00:10:00 --end 00:15:30 --json
```

| Option | Default | Description |
|---|---|---|
| `-i, --input <PATH>` | (required) | Input video. |
| `-o, --output <DIR>` | `scenes` | Output directory, created if missing. |
| `-t, --threshold <FLOAT>` | `0.32` | Hybrid score needed to start a new scene on a hard cut (0.0-1.0). Lower means more cuts. |
| `-s, --transition-sensitivity <FLOAT>` | `0.5` | Sensitivity to gradual transitions such as fades and dissolves (0.0-1.0). Higher detects subtler/slower transitions; `0` disables. |
| `--min-scene-len <SECONDS>` | `0.5` | Minimum time between two cuts. |
| `--flash-len <TIME>` | `0.2` | A cut whose image returns to the previous shot within this time is discarded (0 disables). |
| `--start <TIME>` | start of video | Start analyzing at this timestamp (seconds or `[HH:]MM:SS[.mmm]`). |
| `--end <TIME>` | end of video | Stop analyzing at this timestamp (seconds or `[HH:]MM:SS[.mmm]`). |
| `-f, --format <EXT>` | `jpg` | `jpg`, `png` or `webp`. |
| `-q, --quality <1-100>` | `90` | Quality for jpg/webp. WebP at 100 is lossless. |
| `--sharpest-window <N>` | `3` | Frames after each cut compared by sharpness. `1` disables it. |
| `--keyframe-pos <FLOAT>` | `0.0` | Relative position inside each scene (`0.0-1.0`) where keyframe selection starts. |
| `--skip-blank` | off | Discard scenes that are entirely black or featureless (e.g. fade-to-black holds). |
| `--json` | off | Write `scenes.json` to the output directory. |
| `--contact-sheet` | off | Write a tiled `contact_sheet.<ext>` overview image to the output directory. |
| `--contact-cols <N>` | `4` | Number of columns in the contact sheet grid. |
| `--html` | off | Write a self-contained visual `scenes.html` report to the output directory. |
| `--csv` | off | Write `scenes.csv` with per-scene timestamps and scores to the output directory. |
| `--edl` | off | Write a CMX 3600 `scenes.edl` timeline (Resolve, Premiere, FCP) to the output directory. |
| `--split-video` | off | Split the input video into one clip per scene (`clip_0001_...mp4`). |
| `--split-copy` | off | Use lossless stream copy (`-c copy`) with `--split-video` instead of frame-accurate re-encoding. |
| `--hwaccel` | off | Pass `-hwaccel auto` to FFmpeg in the detection pass. |
| `--analysis-width <PX>` | `320` | Width of the detection stream. |
| `--max-width <PX>` | original | Downscale exported frames to at most this width. |
| `--hist-weight <FLOAT>` | `0.5` | Weight of the histogram term; block SAD gets the rest. |
| `-j, --jobs <N>` | half the cores | Scenes extracted and encoded concurrently. |
| `--ffmpeg`, `--ffprobe <PATH>` | from `PATH` | Explicit FFmpeg binaries. |
| `--quiet` | off | No progress bars or summary. |

### Output

Images are named `scene_<index>_<MMmSSs>.<ext>` after the scene start time, for
example `scene_0001_00m00s.jpg` or `scene_0042_12m34s.jpg`. Videos longer than
one hour use `scene_0107_01h02m03s.jpg`. The 4-digit index keeps them in order.

`scenes.json` (with `--json`):

```json
{
  "tool": "framecut",
  "version": "0.1.0",
  "input": "movie.mp4",
  "video": { "width": 1920, "height": 1080, "fps": 23.976, "duration": 5400.2, "codec": "h264", "rotation": 0, "...": "..." },
  "settings": { "threshold": 0.32, "transition_sensitivity": 0.5, "min_scene_len": 0.5, "flash_len": 0.2, "sharpest_window": 3, "...": "..." },
  "total_frames": 129480,
  "scene_count": 1312,
  "scenes": [
    {
      "index": 2,
      "frame": 290,
      "timestamp": "00:00:12.095",
      "seconds": 12.095,
      "cut_frame": 288,
      "cut_timestamp": "00:00:12.012",
      "score": 0.8608,
      "hist_diff": 0.9112,
      "spatial_diff": 0.8104,
      "sharpness": 616.89,
      "end_frame": 410,
      "duration": 5.088,
      "file": "scene_0002_00m12s.jpg"
    }
  ]
}
```

`frame` and `timestamp` belong to the exported frame. `cut_frame` and
`cut_timestamp` mark where the scene starts. They differ when a sharper frame
a few frames after the cut was chosen. `score` is `null` for the first scene.
`sharpness` is measured at the analysis resolution.

### How it works

**Pass 1: detection.** `ffmpeg` decodes the video and scales it to the analysis
size (320×180 for 16:9) with area averaging, then writes raw `rgb24` frames to
stdout. A reader thread reads them from the pipe in batches of 64 frames.
For each batch, in parallel:

1. **Features per frame.** A joint HSV histogram (16 hue × 4 saturation ×
   4 value bins, normalized to sum 1) and a BT.601 luma plane. Pixels with low
   saturation share one hue bin because their hue is mostly noise.
2. **Histogram distance** between frame *N−1* and *N*: half the L1 distance,
   `d_h = ½ Σ |H₁ − H₂|`, from 0 (identical) to 1 (disjoint palettes). It
   catches changes in global color and lighting and ignores motion inside the
   shot.
3. **Block SAD.** The luma plane is split into 8×8 blocks. Each block's mean
   absolute difference is divided by 0.20·255 and capped at 1, and the result
   is averaged over all blocks to give `d_s` in `[0, 1]`. It catches
   structural changes even when both shots share a palette, and a few moving
   objects only saturate a few blocks.
4. **Hybrid score**: `score = w · d_h + (1 − w) · d_s`, with `w = --hist-weight`.

Then, in frame order:

5. **Threshold and cooldown.** A frame with `score ≥ threshold` opens a new
   scene, unless the previous cut was less than `--min-scene-len` seconds
   earlier.
6. **Gradual transitions.** When `--transition-sensitivity` is above `0`,
   sampled lookback anchors from the current scene are compared against the
   current frame using HSV histogram distance and coarse macro-block brightness
   (which ignores minor camera drift). Once multi-frame progression crosses the
   sensitivity threshold, the detector tracks the transition until the incoming
   shot settles so the exported keyframe is not taken mid-dissolve, cancelling
   it if the image reverts to the outgoing shot.
7. **Flash suppression.** A new cut stays pending for `--flash-len` seconds.
   If a frame inside that window looks like the last frame before the cut
   again, the cut was a flash and is dropped. The cooldown alone cannot catch a
   flash that happens long after the previous cut.

8. **Sharpest non-blank frame.** The luma plane of each frame is filtered with
   the 3×3 Laplacian kernel `[0 1 0; 1 −4 1; 0 1 0]`. Starting at the scene
   cut (or at `--keyframe-pos` inside the scene), up to `--sharpest-window`
   frames are evaluated and the sharpest non-blank frame is exported. If that
   initial window is black or completely flat, `framecut` scans up to 3 seconds
   ahead inside the scene for visible content; `--skip-blank` drops scenes that
   remain entirely blank.

Timestamps come from ffmpeg's `showinfo` filter, which a separate thread reads
from ffmpeg's stderr, so variable frame-rate sources are timed correctly.

**Pass 2: extraction.** Scenes whose frames share a GOP, or sit in nearby ones,
are extracted by a single `ffmpeg` call, so the same frames are not decoded
repeatedly. The call seeks to the midpoint between the first exported frame and
the one before it, a position that cannot round onto the wrong frame, and
outputs exactly one frame per scene at full or `--max-width` resolution.
Lanczos scaling is only used when the size changes. Decoding runs on the CPU
even with `--hwaccel`, since opening a GPU context for a few frames costs more
than it saves. Groups are processed in parallel (`--jobs`).

**Limitations.** Very long multi-second dissolves (> 2–3 s) or dissolves
between shots with nearly identical palettes and brightness may need a higher
`--transition-sensitivity` (up to `1.0`). Very fast whip pans can look like
cuts; raise `--min-scene-len`, raise `--threshold`, or lower
`--transition-sensitivity` if they do.

### Library

Without the default features, the crate leaves out `clap`, `indicatif` and
`anyhow`:

```toml
framecut = { version = "0.1", default-features = false }
```

```rust
use std::path::Path;
use framecut::{detect_scenes, DetectionOptions, FramecutError};

fn main() -> Result<(), FramecutError> {
    let on_progress = |frames: u64| eprintln!("+{frames} frames");
    let opts = DetectionOptions::default();
    let result = detect_scenes(Path::new("movie.mp4"), &opts, Some(&on_progress))?;
    println!("{} scenes", result.scenes.len());
    Ok(())
}
```

Progress goes to any closure or `ProgressReporter`. For long recordings or
real-time pipelines, `detect_scenes_streaming` emits each `SceneJob` as soon as
its closing cut is confirmed in bounded `O(1)` memory. `exporter::export_all`
runs on the current `rayon` pool, so repeated calls do not rebuild it. Add
`features = ["webp-lossy"]` for lossy WebP.

### License

Released under the MIT License. See [LICENSE](LICENSE).

---

## Español

### Características

- Motor de detección nativo en Rust: diferencia de histograma HSV + SAD por
  bloques, combinados en un `scene_score` ponderado en `[0, 1]`.
- Detección de transiciones graduales (`-s, --transition-sensitivity`) para
  fundidos y encadenados (*dissolves*), esperando a que el nuevo plano se
  estabilice antes de elegir el fotograma clave.
- Enfriamiento temporal (`--min-scene-len`) y supresión de flashes
  (`--flash-len`) contra estroboscopios, relámpagos y flashes de cámara.
- Selección inteligente del fotograma clave: compara los primeros *K* frames de
  cada escena (o alrededor de `--keyframe-pos`) mediante la varianza del
  Laplaciano, saltando automáticamente fotogramas iniciales en negro o vacíos,
  y permitiendo descartar escenas completamente en negro con `--skip-blank`.
- Pipeline en dos pasadas con memoria acotada: detección en streaming sobre un
  flujo diminuto (320 px de ancho por defecto) sin acumular tablas por cada
  frame del video completo, y extracción a resolución completa solo de los
  frames que se exportan.
- Timestamps exactos en video de frame rate variable, leídos del filtro
  `showinfo` de FFmpeg.
- Cálculo de métricas, extracción y codificación en paralelo con `rayon`.
- Salida `jpg`, `png` y `webp`; reportes JSON, CSV (`--csv`), líneas de tiempo
  CMX 3600 EDL (`--edl`), hojas de contactos (`--contact-sheet`), reportes HTML
  interactivos (`--html`) y división del video en clips por escena
  (`--split-video`).
- No enlaza librerías de FFmpeg: `ffmpeg`/`ffprobe` se ejecutan como
  subprocesos, así que compilar es un simple `cargo build` en Linux y Windows.

### Requisitos

- Rust 1.80 o superior (se recomienda `rustup`).
- FFmpeg 5.1 o superior (`ffmpeg` y `ffprobe`) en el `PATH`, o indicados con
  `--ffmpeg` / `--ffprobe` (variables `FRAMECUT_FFMPEG` / `FRAMECUT_FFPROBE`).
- Un compilador de C para la feature por defecto `webp-lossy` (el crate `cc`
  compila libwebp desde el código fuente). En Windows bastan las herramientas
  MSVC que Rust ya necesita. Con `--no-default-features --features cli` se omite y la salida
  WebP pasa a ser sin pérdida.

### Compilación

**Linux**

```bash
# FFmpeg: Debian/Ubuntu: sudo apt install ffmpeg
#         Fedora:        sudo dnf install ffmpeg
#         Arch:          sudo pacman -S ffmpeg
cargo build --release
./target/release/framecut --help
```

**Windows (PowerShell)**

```powershell
# Rust: https://rustup.rs (toolchain MSVC, instala las Build Tools de Visual Studio)
# FFmpeg, cualquiera de:
winget install Gyan.FFmpeg
# choco install ffmpeg
# scoop install ffmpeg
cargo build --release
.\target\release\framecut.exe --help
```

**Compilación cruzada a Windows desde Linux**

```bash
rustup target add x86_64-pc-windows-gnu
sudo apt install mingw-w64          # o: sudo dnf install mingw64-gcc
cargo build --release --target x86_64-pc-windows-gnu
```

Como FFmpeg no se enlaza, no hay librerías del sistema que compilar para otra
plataforma. Basta con que `ffmpeg.exe` esté en la máquina de destino. En
Windows los subprocesos se lanzan con `CREATE_NO_WINDOW`, así que no aparecen
ventanas de consola si `framecut` se integra en una aplicación gráfica.

Los tests se ejecutan con `cargo test`.

### Uso

```bash
# Valores por defecto: jpg, calidad 90, umbral 0.32, transiciones 0.5, escena mínima 0.5 s, salida ./scenes
framecut -i pelicula.mp4

# WebP calidad 80, reporte JSON, decodificación por hardware
framecut -i pelicula.mkv -o frames -f webp -q 80 --json --hwaccel

# Mayor sensibilidad en cortes y transiciones, escenas más largas, miniaturas de máximo 1280 px
framecut -i trailer.mov -o miniaturas -t 0.25 -s 0.75 --min-scene-len 1.0 --max-width 1280

# Solo cortes directos (desactiva fundidos/dissolves) y sin análisis de nitidez
framecut -i clip.mp4 -s 0 --sharpest-window 1

# Analizar solo un rango de tiempo (acepta segundos o [HH:]MM:SS[.mmm])
framecut -i pelicula.mp4 --start 00:10:00 --end 00:15:30 --json
```

| Opción | Por defecto | Descripción |
|---|---|---|
| `-i, --input <PATH>` | (obligatorio) | Video de entrada. |
| `-o, --output <DIR>` | `scenes` | Directorio de salida; se crea si no existe. |
| `-t, --threshold <FLOAT>` | `0.32` | Puntuación híbrida necesaria para iniciar una escena en un corte directo (0.0-1.0). Más bajo detecta más cortes. |
| `-s, --transition-sensitivity <FLOAT>` | `0.5` | Sensibilidad para transiciones graduales como fundidos y *dissolves* (0.0-1.0). Más alto detecta transiciones más sutiles o lentas; `0` lo desactiva. |
| `--min-scene-len <SEGUNDOS>` | `0.5` | Tiempo mínimo entre dos cortes. |
| `--flash-len <TIEMPO>` | `0.2` | Se descarta el corte si la imagen vuelve al plano anterior dentro de este tiempo (0 lo desactiva). |
| `--start <TIEMPO>` | inicio | Empieza a analizar en este instante (segundos o `[HH:]MM:SS[.mmm]`). |
| `--end <TIEMPO>` | final | Detiene el análisis en este instante (segundos o `[HH:]MM:SS[.mmm]`). |
| `-f, --format <EXT>` | `jpg` | `jpg`, `png` o `webp`. |
| `-q, --quality <1-100>` | `90` | Calidad para jpg/webp. WebP con 100 es sin pérdida. |
| `--sharpest-window <N>` | `3` | Frames tras cada corte que se comparan por nitidez. `1` lo desactiva. |
| `--keyframe-pos <FLOAT>` | `0.0` | Posición relativa dentro de cada escena (`0.0-1.0`) donde inicia la selección del frame. |
| `--skip-blank` | no | Descarta escenas cuyos frames sean todos negros o planos vacíos. |
| `--json` | no | Escribe `scenes.json` en el directorio de salida. |
| `--contact-sheet` | no | Genera una cuadrícula `contact_sheet.<ext>` con todas las escenas en el directorio de salida. |
| `--contact-cols <N>` | `4` | Número de columnas de la hoja de contactos. |
| `--html` | no | Genera un reporte visual interactivo `scenes.html` en el directorio de salida. |
| `--csv` | no | Escribe `scenes.csv` con marcas de tiempo y puntuaciones por escena. |
| `--edl` | no | Escribe una línea de tiempo CMX 3600 `scenes.edl` (Resolve, Premiere, FCP). |
| `--split-video` | no | Corta el video de entrada en un clip por escena (`clip_0001_...mp4`). |
| `--split-copy` | no | Usa copia directa de streams (`-c copy`) con `--split-video` en vez de recodificar. |
| `--hwaccel` | no | Pasa `-hwaccel auto` a FFmpeg en la pasada de detección. |
| `--analysis-width <PX>` | `320` | Ancho del stream de detección. |
| `--max-width <PX>` | original | Reduce los frames exportados a este ancho como máximo. |
| `--hist-weight <FLOAT>` | `0.5` | Peso del término de histograma; el SAD por bloques recibe el resto. |
| `-j, --jobs <N>` | mitad de los núcleos | Escenas extraídas y codificadas en paralelo. |
| `--ffmpeg`, `--ffprobe <PATH>` | del `PATH` | Ejecutables de FFmpeg explícitos. |
| `--quiet` | no | Sin barras de progreso ni resumen. |

### Salida

Las imágenes se nombran `scene_<índice>_<MMmSSs>.<ext>` según el inicio de la
escena, por ejemplo `scene_0001_00m00s.jpg` o `scene_0042_12m34s.jpg`. Los
videos de más de una hora usan `scene_0107_01h02m03s.jpg`. El índice de 4
dígitos mantiene el orden.

En `scenes.json` (con `--json`), `frame` y `timestamp` corresponden al frame
exportado, y `cut_frame` y `cut_timestamp` al inicio de la escena. Difieren
cuando se eligió un frame más nítido unos frames después del corte. `score` es
`null` en la primera escena. `sharpness` se mide a la resolución de análisis.
El formato completo aparece en la sección en
inglés.

### Cómo funciona

**Pasada 1: detección.** `ffmpeg` decodifica el video, lo escala al tamaño de
análisis (320×180 en 16:9) promediando por área y escribe frames `rgb24`
crudos en stdout. Un hilo lector los toma del pipe en lotes de 64. Para cada
lote, en paralelo:

1. **Características por frame.** Un histograma HSV conjunto (16 tonos ×
   4 saturaciones × 4 valores, normalizado para sumar 1) y un plano de luma
   BT.601. Los píxeles poco saturados comparten un único bin de tono porque su
   tono es básicamente ruido.
2. **Distancia de histograma** entre el frame *N−1* y *N*: la mitad de la
   distancia L1, `d_h = ½ Σ |H₁ − H₂|`, de 0 (idénticos) a 1 (paletas
   disjuntas). Detecta cambios globales de color e iluminación e ignora el
   movimiento dentro del plano.
3. **SAD por bloques.** El plano de luma se divide en bloques de 8×8. La
   diferencia absoluta media de cada bloque se divide entre 0.20·255 y se
   limita a 1, y el resultado se promedia sobre todos los bloques para obtener
   `d_s` en `[0, 1]`. Detecta cambios estructurales aunque ambos planos
   compartan paleta, y unos pocos objetos en movimiento solo saturan unos
   pocos bloques.
4. **Puntuación híbrida**: `score = w · d_h + (1 − w) · d_s`, con
   `w = --hist-weight`.

Después, en orden de frames:

5. **Umbral y enfriamiento.** Un frame con `score ≥ threshold` abre una escena
   nueva, salvo que el corte anterior esté a menos de `--min-scene-len`
   segundos.
6. **Transiciones graduales.** Cuando `--transition-sensitivity` es mayor que
   `0`, se comparan puntos de referencia recientes de la escena actual contra
   el frame actual combinando distancia de histograma HSV y brillo medio por
   macrobloques (que ignora pequeños desplazamientos de cámara). Al superar el
   umbral de sensibilidad tras varios pasos graduales, el detector espera a que
   el plano entrante se estabilice para no exportar un frame a mitad del
   encadenado, y descarta la transición si la imagen vuelve al plano anterior.
7. **Supresión de flashes.** Cada corte nuevo queda pendiente durante
   `--flash-len` segundos. Si en esa ventana algún frame vuelve a parecerse al
   último frame anterior al corte, era un flash y se descarta. El enfriamiento
   por sí solo no detecta un flash que ocurre mucho después del corte anterior.

8. **Frame más nítido y no vacío.** El plano de luma de cada frame se filtra
   con el kernel Laplaciano 3×3 `[0 1 0; 1 −4 1; 0 1 0]`. A partir del inicio
   de la escena (o de `--keyframe-pos`), entre los `--sharpest-window` frames
   evaluados se exporta el más nítido que no sea negro ni plano. Si esa ventana
   inicial está en negro o vacía, `framecut` busca hasta 3 segundos hacia
   adelante dentro de la escena; con `--skip-blank` se descartan las escenas
   completamente vacías.

Los timestamps salen del filtro `showinfo` de FFmpeg, que se lee de stderr en
paralelo, así que las fuentes con frame rate variable quedan bien
sincronizadas.

**Pasada 2: extracción.** Las escenas cuyos frames comparten GOP, o están en
GOP cercanos, se extraen con una sola llamada a `ffmpeg`, así que no se
decodifican los mismos frames varias veces. La llamada hace seek al punto medio
entre el primer frame exportado y el anterior, una posición que no puede
redondear a un frame equivocado, y emite exactamente un frame por escena a
resolución completa o `--max-width`. El escalado Lanczos solo se usa cuando
cambia el tamaño. La decodificación se hace en CPU incluso con `--hwaccel`,
porque abrir un contexto de GPU para unos pocos frames cuesta más de lo que
ahorra. Los grupos se procesan en paralelo (`--jobs`).

**Limitaciones.** Los encadenados muy largos (de más de 2–3 s) o entre planos
con paleta y brillo casi idénticos pueden requerir subir
`--transition-sensitivity` (hasta `1.0`). Los paneos muy rápidos pueden parecer
cortes; si pasa, sube `--min-scene-len`, sube `--threshold` o baja
`--transition-sensitivity`.

### Librería

Sin las features por defecto, el crate no incluye `clap`, `indicatif` ni
`anyhow`:

```toml
framecut = { version = "0.1", default-features = false }
```

El ejemplo de uso está en la sección en inglés. El progreso se recibe con
cualquier closure o `ProgressReporter`, y los errores son de tipo
`FramecutError`. Para grabaciones largas o flujos continuos,
`detect_scenes_streaming` entrega cada `SceneJob` en cuanto se confirma el
siguiente corte usando memoria constante `O(1)`. `exporter::export_all` usa el
pool de `rayon` actual, así que llamarla muchas veces no lo vuelve a crear.
Añade `features = ["webp-lossy"]` para WebP con pérdida.

### Licencia

Distribuido bajo la licencia MIT. Consulta el archivo [LICENSE](LICENSE).
