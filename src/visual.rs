//! Visual outputs: tiled contact-sheet images and self-contained HTML reports.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::RgbImage;
use rayon::prelude::*;

use crate::decoder::VideoInfo;
use crate::error::{FramecutError, Result};
use crate::exporter::{write_image, ExportedScene, OutputFormat, ReportSettings};

/// Layout settings for [`write_contact_sheet`].
#[derive(Debug, Clone, Copy)]
pub struct ContactSheetOptions {
    /// Number of columns in the grid (`>= 1`).
    pub columns: u32,
    /// Width of each thumbnail tile in pixels.
    pub thumb_width: u32,
    /// Output image format.
    pub format: OutputFormat,
    /// Encoding quality for lossy formats (`1..=100`).
    pub quality: u8,
}

impl Default for ContactSheetOptions {
    fn default() -> Self {
        Self {
            columns: 4,
            thumb_width: 360,
            format: OutputFormat::Jpg,
            quality: 90,
        }
    }
}

/// Padding around and between tiles on the contact sheet.
const TILE_GAP: u32 = 12;
/// Dark slate canvas color.
const BG_COLOR: [u8; 3] = [18, 20, 24];

/// Renders a tiled `contact_sheet.<ext>` into `out_dir` from the exported scene images.
///
/// Returns `Ok(None)` if `scenes` contains no exported image files.
pub fn write_contact_sheet(
    out_dir: &Path,
    video: &VideoInfo,
    scenes: &[ExportedScene],
    opts: &ContactSheetOptions,
) -> Result<Option<PathBuf>> {
    let items: Vec<&ExportedScene> = scenes.iter().filter(|s| s.file.is_some()).collect();
    if items.is_empty() {
        return Ok(None);
    }

    let cols = opts.columns.max(1).min(items.len() as u32);
    let rows = (items.len() as u32).div_ceil(cols);
    let tile_w = opts.thumb_width.max(64).min(video.width.max(64));
    let tile_h = ((video.height as f64) * (tile_w as f64) / (video.width.max(1) as f64))
        .round()
        .max(36.0) as u32;

    let tiles: Vec<RgbImage> = items
        .par_iter()
        .map(|scene| -> Result<RgbImage> {
            let rel = scene.file.as_deref().expect("filtered to Some");
            let img_path = out_dir.join(rel);
            let decoded = image::open(&img_path)
                .map_err(|e| FramecutError::WriteFile {
                    path: img_path.clone(),
                    source: std::io::Error::other(e),
                })?
                .to_rgb8();
            let mut thumb = if decoded.width() == tile_w && decoded.height() == tile_h {
                decoded
            } else {
                image::imageops::resize(&decoded, tile_w, tile_h, FilterType::Triangle)
            };
            let label = format!("#{:04} {}", scene.index, trim_ms(&scene.timestamp));
            draw_badge(&mut thumb, &label);
            Ok(thumb)
        })
        .collect::<Result<Vec<_>>>()?;

    let sheet_w = cols * tile_w + (cols + 1) * TILE_GAP;
    let sheet_h = rows * tile_h + (rows + 1) * TILE_GAP;
    let mut canvas = vec![0u8; (sheet_w as usize) * (sheet_h as usize) * 3];
    for px in canvas.chunks_exact_mut(3) {
        px.copy_from_slice(&BG_COLOR);
    }

    let stride = sheet_w as usize * 3;
    let tile_row_bytes = tile_w as usize * 3;
    for (idx, tile) in tiles.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let x0 = (TILE_GAP + col * (tile_w + TILE_GAP)) as usize;
        let y0 = (TILE_GAP + row * (tile_h + TILE_GAP)) as usize;
        let raw = tile.as_raw();
        for y in 0..tile_h as usize {
            let dst_off = (y0 + y) * stride + x0 * 3;
            let src_off = y * tile_row_bytes;
            canvas[dst_off..dst_off + tile_row_bytes]
                .copy_from_slice(&raw[src_off..src_off + tile_row_bytes]);
        }
    }

    let out_path = out_dir.join(format!("contact_sheet.{}", opts.format.extension()));
    write_image(
        &out_path,
        &canvas,
        sheet_w,
        sheet_h,
        opts.format,
        opts.quality,
    )?;
    Ok(Some(out_path))
}

/// Drops milliseconds from `HH:MM:SS.mmm` for compact tile badges (`HH:MM:SS` or `MM:SS`).
fn trim_ms(ts: &str) -> &str {
    let base = ts.split('.').next().unwrap_or(ts);
    base.strip_prefix("00:").unwrap_or(base)
}

/// Draws a dark translucent pill badge with crisp 5x7 bitmap text in the bottom-left corner.
fn draw_badge(img: &mut RgbImage, text: &str) {
    let (w, h) = (img.width(), img.height());
    let scale: u32 = if w >= 240 { 2 } else { 1 };
    let glyph_w = 5 * scale;
    let glyph_h = 7 * scale;
    let spacing = scale;
    let pad_x = 4 * scale;
    let pad_y = 3 * scale;
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }

    let text_w = chars.len() as u32 * (glyph_w + spacing) - spacing;
    let box_w = (text_w + 2 * pad_x).min(w);
    let box_h = (glyph_h + 2 * pad_y).min(h);
    let margin = (4 * scale).min(w.saturating_sub(box_w) / 2);
    let x0 = margin;
    let y0 = h.saturating_sub(box_h + margin);

    // Darken the badge rectangle for legibility on bright and dark shots alike.
    for y in y0..(y0 + box_h).min(h) {
        for x in x0..(x0 + box_w).min(w) {
            let p = img.get_pixel_mut(x, y);
            p.0[0] = (p.0[0] as u16 / 4) as u8;
            p.0[1] = (p.0[1] as u16 / 4) as u8;
            p.0[2] = (p.0[2] as u16 / 4) as u8;
        }
    }

    let mut cx = x0 + pad_x;
    let cy = y0 + pad_y;
    for ch in chars {
        let bitmap = glyph_5x7(ch);
        for (row, &bits) in bitmap.iter().enumerate() {
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = cx + col * scale + dx;
                            let py = cy + row as u32 * scale + dy;
                            if px < w && py < h {
                                img.put_pixel(px, py, image::Rgb([242, 245, 250]));
                            }
                        }
                    }
                }
            }
        }
        cx += glyph_w + spacing;
    }
}

/// Minimal 5x7 pixel font for digits and timestamp punctuation.
fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110],
        '#' => [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010],
        _ => [0; 7],
    }
}

/// Writes a self-contained `scenes.html` visual report into `out_dir` and returns its path.
pub fn write_html_report(
    out_dir: &Path,
    input: &Path,
    video: &VideoInfo,
    settings: &ReportSettings,
    total_frames: u64,
    scenes: &[ExportedScene],
) -> Result<PathBuf> {
    let path = out_dir.join("scenes.html");
    let file = File::create(&path).map_err(|source| FramecutError::WriteFile {
        path: path.clone(),
        source,
    })?;
    let mut out = BufWriter::new(file);
    write_html_to_writer(&mut out, input, video, settings, total_frames, scenes).map_err(
        |source| FramecutError::WriteFile {
            path: path.clone(),
            source,
        },
    )?;
    Ok(path)
}

fn write_html_to_writer<W: Write>(
    w: &mut W,
    input: &Path,
    video: &VideoInfo,
    settings: &ReportSettings,
    total_frames: u64,
    scenes: &[ExportedScene],
) -> std::io::Result<()> {
    let input_name = input
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| input.to_string_lossy());
    let title = escape_html(&input_name);
    let full_input = escape_html(&input.display().to_string());
    let codec = escape_html(&video.codec);
    let duration_str = video
        .duration
        .map(crate::exporter::format_timestamp)
        .unwrap_or_else(|| "n/a".into());

    write!(
        w,
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>framecut — {title}</title>
<style>
  :root {{
    --bg: #0f1115;
    --panel: #181b22;
    --border: #272c38;
    --text: #e7eaf0;
    --muted: #939bb0;
    --accent: #5b9cf6;
    --badge: #232836;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  header {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 20px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 1.25rem; font-weight: 600; }}
  .meta {{ color: var(--muted); font-size: 0.88rem; display: flex; flex-wrap: wrap; gap: 8px 18px; }}
  .controls {{
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px 20px;
    font-size: 0.88rem;
  }}
  input[type="search"], input[type="range"] {{
    accent-color: var(--accent);
  }}
  input[type="search"] {{
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    min-width: 200px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(270px, 1fr));
    gap: 16px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .thumb-wrap {{
    display: block;
    background: #08090c;
    aspect-ratio: {vw} / {vh};
    overflow: hidden;
  }}
  .thumb-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .body {{ padding: 12px 14px; font-size: 0.84rem; }}
  .row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }}
  .idx {{
    background: var(--badge);
    color: var(--accent);
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.78rem;
  }}
  .ts {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }}
  .sub {{ color: var(--muted); margin-top: 6px; display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 0.79rem; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="meta">
    <span title="{full_input}">Codec: <strong>{codec}</strong></span>
    <span>Resolution: <strong>{vw}&times;{vh}</strong></span>
    <span>FPS: <strong>{fps:.3}</strong></span>
    <span>Duration: <strong>{duration_str}</strong></span>
    <span>Analyzed frames: <strong>{total_frames}</strong></span>
    <span>Scenes: <strong id="visible-count">{scene_count}</strong> / {scene_count}</span>
    <span>Threshold: <strong>{th:.2}</strong> (transitions <strong>{tr:.2}</strong>)</span>
  </div>
  <div class="controls">
    <label>Filter: <input id="q" type="search" placeholder="Scene # or timestamp..."></label>
    <label>Min cut score: <input id="min-score" type="range" min="0" max="1" step="0.01" value="0"> <span id="min-score-val">0.00</span></label>
  </div>
</header>
<main class="grid" id="grid">
"#,
        vw = video.width.max(1),
        vh = video.height.max(1),
        fps = video.fps,
        scene_count = scenes.len(),
        th = settings.threshold,
        tr = settings.transition_sensitivity,
    )?;

    for scene in scenes {
        let score_num = scene.score.unwrap_or(1.0);
        let score_label = scene
            .score
            .map(|s| format!("{s:.4}"))
            .unwrap_or_else(|| "start".into());
        let search_key = format!(
            "#{} {} {} frame {}",
            scene.index,
            scene.timestamp,
            scene.file.as_deref().unwrap_or(""),
            scene.frame
        );
        writeln!(
            w,
            r#"  <article class="card" data-score="{score_num:.4}" data-key="{key}">"#,
            key = escape_html(&search_key.to_lowercase()),
        )?;
        if let Some(file) = &scene.file {
            let escaped_file = escape_html(file);
            writeln!(
                w,
                r#"    <a class="thumb-wrap" href="{escaped_file}" target="_blank" rel="noopener"><img loading="lazy" src="{escaped_file}" alt="Scene {idx} at {ts}"></a>"#,
                idx = scene.index,
                ts = escape_html(&scene.timestamp),
            )?;
        }
        writeln!(
            w,
            r#"    <div class="body">
      <div class="row"><span class="idx">#{idx}</span><span class="ts">{ts}</span></div>
      <div class="sub">
        <span>Frame {frame}</span>
        <span>Dur {dur:.2}s</span>
        <span>Score {score_label}</span>"#,
            idx = scene.index,
            ts = escape_html(&scene.timestamp),
            frame = scene.frame,
            dur = scene.duration,
        )?;
        if let (Some(h), Some(sp)) = (scene.hist_diff, scene.spatial_diff) {
            writeln!(w, r#"        <span>H {h:.2} / S {sp:.2}</span>"#)?;
        }
        if let Some(sh) = scene.sharpness {
            writeln!(w, r#"        <span>Sharp {sh:.1}</span>"#)?;
        }
        writeln!(
            w,
            r#"      </div>
    </div>
  </article>"#
        )?;
    }

    write!(
        w,
        r#"</main>
<script>
  const q = document.getElementById('q');
  const ms = document.getElementById('min-score');
  const msv = document.getElementById('min-score-val');
  const count = document.getElementById('visible-count');
  const cards = Array.from(document.querySelectorAll('.card'));
  function apply() {{
    const term = q.value.trim().toLowerCase();
    const min = parseFloat(ms.value) || 0;
    msv.textContent = min.toFixed(2);
    let shown = 0;
    for (const c of cards) {{
      const ok = (!term || c.dataset.key.includes(term)) && parseFloat(c.dataset.score) >= min;
      c.style.display = ok ? '' : 'none';
      if (ok) shown++;
    }}
    count.textContent = shown;
  }}
  q.addEventListener('input', apply);
  ms.addEventListener('input', apply);
</script>
</body>
</html>
"#
    )?;
    w.flush()
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exporter::write_image;

    fn dummy_video() -> VideoInfo {
        VideoInfo {
            width: 160,
            height: 90,
            coded_width: 160,
            coded_height: 90,
            fps: 24.0,
            duration: Some(10.0),
            frame_count: Some(240),
            codec: "h264".into(),
            rotation: 0,
        }
    }

    fn dummy_settings() -> ReportSettings {
        ReportSettings {
            threshold: 0.32,
            transition_sensitivity: 0.5,
            min_scene_len: 0.5,
            flash_len: 0.2,
            hist_weight: 0.5,
            sharpest_window: 3,
            keyframe_pos: 0.0,
            skip_blank: false,
            start: None,
            end: None,
            analysis_width: 160,
            analysis_height: 90,
            export_width: 160,
            export_height: 90,
            format: "jpg",
            quality: 85,
            hwaccel: false,
        }
    }

    #[test]
    fn generates_contact_sheet_and_html_report() {
        let dir = std::env::temp_dir().join(format!("framecut-visual-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (w, h) = (160u32, 90u32);
        let mut scenes = Vec::new();
        for idx in 1..=3 {
            let fname = format!("scene_{idx:04}_00m0{idx}s.png");
            let rgb = vec![(idx * 60) as u8; (w * h * 3) as usize];
            write_image(&dir.join(&fname), &rgb, w, h, OutputFormat::Png, 90).unwrap();
            scenes.push(ExportedScene {
                index: idx,
                frame: idx as u64 * 24,
                timestamp: format!("00:00:0{idx}.000"),
                seconds: idx as f64,
                cut_frame: idx as u64 * 24,
                cut_timestamp: format!("00:00:0{idx}.000"),
                cut_seconds: idx as f64,
                score: (idx > 1).then_some(0.75),
                hist_diff: (idx > 1).then_some(0.70),
                spatial_diff: (idx > 1).then_some(0.80),
                sharpness: Some(123.4),
                end_frame: (idx as u64 + 1) * 24,
                end_timestamp: format!("00:00:0{}.000", idx + 1),
                end_seconds: (idx + 1) as f64,
                duration: 1.0,
                file: Some(fname),
            });
        }

        let video = dummy_video();
        let sheet = write_contact_sheet(
            &dir,
            &video,
            &scenes,
            &ContactSheetOptions {
                columns: 2,
                thumb_width: 120,
                format: OutputFormat::Jpg,
                quality: 85,
            },
        )
        .unwrap()
        .unwrap();
        assert!(sheet.is_file());
        let sheet_img = image::open(&sheet).unwrap();
        // 2 columns of 120px + 3 gaps of 12px = 276px wide.
        assert_eq!(sheet_img.width(), 2 * 120 + 3 * TILE_GAP);

        let html_path = write_html_report(
            &dir,
            Path::new("my <movie>&clip.mp4"),
            &video,
            &dummy_settings(),
            240,
            &scenes,
        )
        .unwrap();
        let html = std::fs::read_to_string(html_path).unwrap();
        assert!(html.contains("my &lt;movie&gt;&amp;clip.mp4"));
        assert!(html.contains("scene_0001_00m01s.png"));
        assert!(html.contains("Score 0.7500"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
