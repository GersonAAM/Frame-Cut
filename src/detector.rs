//! Shot-boundary detection on low-resolution RGB24 frames.
//!
//! Each frame is reduced to a [`FrameFeatures`] (joint HSV histogram plus a luma
//! plane). Consecutive frames are compared with two complementary metrics:
//!
//! * **Histogram distance**: half the L1 distance between normalized HSV
//!   histograms, in `[0, 1]`. Reacts to global changes in palette and lighting
//!   and is insensitive to motion inside the shot.
//! * **Block SAD**: the luma plane is split into 8x8 blocks; for each block the
//!   mean absolute difference is normalized and saturated, then averaged over
//!   all blocks, in `[0, 1]`. Reacts to structural/spatial changes even when two
//!   shots share the same colors.
//!
//! The hybrid `scene_score` is a weighted sum of both. A [`CutDetector`] applies
//! the threshold and the minimum scene length (temporal cooldown), and a
//! [`ShotDetector`] adds flash suppression on top of it.

/// Hue bins (only used for pixels with meaningful saturation).
pub const HUE_BINS: usize = 16;
/// Saturation bins.
pub const SAT_BINS: usize = 4;
/// Value (brightness) bins.
pub const VAL_BINS: usize = 4;
/// Total histogram bins.
pub const HIST_BINS: usize = HUE_BINS * SAT_BINS * VAL_BINS;

/// Side of the square blocks used by the block-SAD metric.
pub const BLOCK_SIZE: usize = 8;
/// Per-block mean absolute difference (as a fraction of 255) at which a block
/// counts as fully changed.
pub const BLOCK_SATURATION: f32 = 0.20;

/// Per-frame data needed to compare it with its neighbours.
#[derive(Debug, Clone)]
pub struct FrameFeatures {
    pub width: usize,
    pub height: usize,
    /// Normalized joint HSV histogram (sums to 1).
    pub hist: [f32; HIST_BINS],
    /// BT.601 luma plane.
    pub luma: Vec<u8>,
}

impl Default for FrameFeatures {
    /// Empty features, to be filled with [`FrameFeatures::update`].
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            hist: [0.0; HIST_BINS],
            luma: Vec::new(),
        }
    }
}

impl FrameFeatures {
    /// Computes features from packed RGB24 pixels.
    pub fn from_rgb(rgb: &[u8], width: usize, height: usize) -> Self {
        let mut features = Self::default();
        features.update(rgb, width, height);
        features
    }

    /// Recomputes the features from another frame, reusing the luma buffer.
    pub fn update(&mut self, rgb: &[u8], width: usize, height: usize) {
        let pixels = width * height;
        assert_eq!(
            rgb.len(),
            pixels * 3,
            "RGB buffer does not match {width}x{height}"
        );
        self.width = width;
        self.height = height;

        // Luma goes in its own pass so that the compiler can vectorize it.
        self.luma.resize(pixels, 0);
        for (y, px) in self.luma.iter_mut().zip(rgb.chunks_exact(3)) {
            *y = luma_601(px[0], px[1], px[2]);
        }

        let mut counts = [0u32; HIST_BINS];
        for px in rgb.chunks_exact(3) {
            counts[hsv_bin(px[0], px[1], px[2])] += 1;
        }
        let norm = if pixels > 0 { 1.0 / pixels as f32 } else { 0.0 };
        self.hist = counts.map(|c| c as f32 * norm);
    }
}

/// Components of the score between two frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreParts {
    pub hist: f32,
    pub spatial: f32,
    pub combined: f32,
}

/// Hybrid score between two consecutive frames, in `[0, 1]`.
/// `hist_weight` is the weight of the histogram term; block SAD gets `1 - hist_weight`.
pub fn scene_score(prev: &FrameFeatures, cur: &FrameFeatures, hist_weight: f32) -> ScoreParts {
    let w = hist_weight.clamp(0.0, 1.0);
    let hist = histogram_distance(&prev.hist, &cur.hist);
    let spatial = block_sad_score(&prev.luma, &cur.luma, cur.width, cur.height);
    ScoreParts {
        hist,
        spatial,
        combined: (w * hist + (1.0 - w) * spatial).clamp(0.0, 1.0),
    }
}

/// Half the L1 distance between two normalized histograms: 0 = identical, 1 = disjoint.
pub fn histogram_distance(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let l1: f32 = a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum();
    (0.5 * l1).clamp(0.0, 1.0)
}

/// Mean over 8x8 blocks of the saturated per-block mean absolute luma difference.
pub fn block_sad_score(a: &[u8], b: &[u8], width: usize, height: usize) -> f32 {
    assert_eq!(a.len(), width * height);
    assert_eq!(b.len(), width * height);
    if width == 0 || height == 0 {
        return 0.0;
    }

    let blocks_x = width.div_ceil(BLOCK_SIZE);
    let blocks_y = height.div_ceil(BLOCK_SIZE);
    let mut total = 0.0f32;

    for by in 0..blocks_y {
        let y0 = by * BLOCK_SIZE;
        let y1 = (y0 + BLOCK_SIZE).min(height);
        let rows_a = &a[y0 * width..y1 * width];
        let rows_b = &b[y0 * width..y1 * width];
        let rows = (y1 - y0) as f32;
        for bx in 0..blocks_x {
            let x0 = bx * BLOCK_SIZE;
            let x1 = (x0 + BLOCK_SIZE).min(width);
            let sum: u32 = rows_a
                .chunks_exact(width)
                .zip(rows_b.chunks_exact(width))
                .map(|(ra, rb)| row_sad(&ra[x0..x1], &rb[x0..x1]))
                .sum();
            let mad = sum as f32 / (rows * (x1 - x0) as f32 * 255.0);
            total += (mad / BLOCK_SATURATION).min(1.0);
        }
    }

    total / (blocks_x * blocks_y) as f32
}

/// Sum of absolute differences between two rows of a block.
#[inline]
fn row_sad(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).map(|(&p, &q)| p.abs_diff(q) as u32).sum()
}

/// BT.601 luma with integer arithmetic.
#[inline]
pub fn luma_601(r: u8, g: u8, b: u8) -> u8 {
    ((77 * r as u32 + 150 * g as u32 + 29 * b as u32 + 128) >> 8) as u8
}

/// Converts packed RGB24 to a luma plane.
pub fn rgb_to_luma(rgb: &[u8]) -> Vec<u8> {
    rgb.chunks_exact(3)
        .map(|p| luma_601(p[0], p[1], p[2]))
        .collect()
}

/// Fractional bits of [`HUE_RECIP`].
const HUE_RECIP_BITS: u32 = 24;

/// `HUE_BINS / (6 * delta)` in fixed point, rounded up, indexed by `delta`.
const HUE_RECIP: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut delta = 1;
    while delta < 256 {
        table[delta] = ((HUE_BINS as u32) << HUE_RECIP_BITS).div_ceil(6 * delta as u32);
        delta += 1;
    }
    table
};

/// Histogram bin of an RGB pixel in the joint HSV space. Pixels with low
/// saturation share a single hue bin, since their hue is mostly noise.
#[inline]
fn hsv_bin(r: u8, g: u8, b: u8) -> usize {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = (max - min) as usize;

    let v_bin = (max as usize * VAL_BINS) >> 8;
    // Saturation is delta / max: count the bin edges it reaches instead of dividing.
    let mut s_bin = 0;
    for edge in 1..SAT_BINS {
        s_bin += (delta > 0 && delta * SAT_BINS >= edge * max as usize) as usize;
    }

    let h_bin = if s_bin == 0 {
        0
    } else {
        let (r, g, b, d) = (r as i32, g as i32, b as i32, delta as i32);
        // Position on the hue circle scaled by delta, in 0..6 * delta.
        let h = if max as i32 == r {
            g - b + if g < b { 6 * d } else { 0 }
        } else if max as i32 == g {
            2 * d + b - r
        } else {
            4 * d + r - g
        };
        ((h as u32 * HUE_RECIP[delta]) >> HUE_RECIP_BITS) as usize
    };

    (h_bin * SAT_BINS + s_bin) * VAL_BINS + v_bin
}

/// Variance of the 3x3 Laplacian over the interior of a grayscale image.
/// Higher means sharper; motion blur and transitions give low values.
pub fn laplacian_variance(gray: &[u8], width: usize, height: usize) -> f64 {
    assert_eq!(gray.len(), width * height);
    if width < 3 || height < 3 {
        return 0.0;
    }

    let mut sum: i64 = 0;
    let mut sum_sq: i64 = 0;
    for y in 1..height - 1 {
        let up = &gray[(y - 1) * width..y * width];
        let mid = &gray[y * width..(y + 1) * width];
        let down = &gray[(y + 1) * width..(y + 2) * width];
        for x in 1..width - 1 {
            let lap = up[x] as i32 + down[x] as i32 + mid[x - 1] as i32 + mid[x + 1] as i32
                - 4 * mid[x] as i32;
            sum += lap as i64;
            sum_sq += (lap * lap) as i64;
        }
    }

    let n = ((width - 2) * (height - 2)) as f64;
    let mean = sum as f64 / n;
    (sum_sq as f64 / n - mean * mean).max(0.0)
}

/// Detector settings.
#[derive(Debug, Clone, Copy)]
pub struct DetectorConfig {
    /// Minimum hybrid score for a cut.
    pub threshold: f32,
    /// Minimum time between consecutive cuts, in seconds.
    pub min_scene_len: f64,
}

/// Applies the threshold and the temporal cooldown to a sequence of scores.
#[derive(Debug, Clone)]
pub struct CutDetector {
    cfg: DetectorConfig,
    last_cut_pts: Option<f64>,
}

impl CutDetector {
    pub fn new(cfg: DetectorConfig) -> Self {
        Self {
            cfg,
            last_cut_pts: None,
        }
    }

    /// Registers the first frame of the video as the start of scene 1.
    pub fn mark_start(&mut self, pts: f64) {
        self.last_cut_pts = Some(pts);
    }

    /// Timestamp of the last accepted cut.
    pub fn last_cut(&self) -> Option<f64> {
        self.last_cut_pts
    }

    /// Undoes an accepted cut by restoring the previous cooldown reference.
    pub fn restore(&mut self, last_cut_pts: Option<f64>) {
        self.last_cut_pts = last_cut_pts;
    }

    /// Feeds the score between the previous frame and the frame at `pts`.
    /// Returns `true` when that frame starts a new scene.
    pub fn update(&mut self, pts: f64, score: f32) -> bool {
        if score < self.cfg.threshold {
            return false;
        }
        if let Some(last) = self.last_cut_pts {
            if pts - last + 1e-6 < self.cfg.min_scene_len {
                return false;
            }
        }
        self.last_cut_pts = Some(pts);
        true
    }
}

/// A confirmed shot boundary: `frame` is the first frame of the new scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cut {
    pub frame: u64,
    pub pts: f64,
    pub score: ScoreParts,
}

#[derive(Debug, Clone)]
struct PendingCut {
    cut: Cut,
    /// Last frame of the previous shot.
    reference: FrameFeatures,
    /// Cooldown reference before this cut was accepted.
    previous_last_cut: Option<f64>,
}

/// Full detection state machine: threshold and cooldown ([`CutDetector`]) plus
/// flash suppression.
///
/// A cut is held as pending for `flash_len` seconds. If any frame inside that
/// window looks like the last frame before the cut again (score below the
/// threshold), the change was a flash, strobe or brief occlusion and the cut is
/// discarded. A cooldown alone cannot catch this when the flash happens long
/// after the previous cut.
#[derive(Debug, Clone)]
pub struct ShotDetector {
    cooldown: CutDetector,
    threshold: f32,
    hist_weight: f32,
    flash_len: f64,
    pending: Option<PendingCut>,
}

impl ShotDetector {
    pub fn new(cfg: DetectorConfig, hist_weight: f32, flash_len: f64) -> Self {
        Self {
            cooldown: CutDetector::new(cfg),
            threshold: cfg.threshold,
            hist_weight,
            flash_len: flash_len.max(0.0),
            pending: None,
        }
    }

    /// Registers the first frame of the video.
    pub fn start(&mut self, pts: f64) {
        self.cooldown.mark_start(pts);
    }

    /// Feeds frame `frame` (at `pts`), its predecessor and their score.
    /// Returns a cut once it is confirmed, which may be a few frames later
    /// than the frame where it happened.
    pub fn push(
        &mut self,
        frame: u64,
        pts: f64,
        prev: &FrameFeatures,
        cur: &FrameFeatures,
        score: ScoreParts,
    ) -> Option<Cut> {
        let mut confirmed = None;

        if let Some(pending) = &self.pending {
            if pts - pending.cut.pts > self.flash_len + 1e-6 {
                confirmed = self.pending.take().map(|p| p.cut);
            } else if scene_score(&pending.reference, cur, self.hist_weight).combined
                < self.threshold
            {
                // Back to the previous shot: it was a flash.
                let pending = self.pending.take().expect("pending cut exists");
                self.cooldown.restore(pending.previous_last_cut);
                return None;
            }
        }

        let previous_last_cut = self.cooldown.last_cut();
        if self.cooldown.update(pts, score.combined) {
            let cut = Cut { frame, pts, score };
            if self.flash_len <= 0.0 {
                return Some(cut);
            }
            // A pending cut that is followed by yet another shot is real.
            if let Some(p) = self.pending.take() {
                confirmed = Some(p.cut);
            }
            self.pending = Some(PendingCut {
                cut,
                reference: prev.clone(),
                previous_last_cut,
            });
        }

        confirmed
    }

    /// Confirms a cut still pending at the end of the stream.
    pub fn finish(&mut self) -> Option<Cut> {
        self.pending.take().map(|p| p.cut)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 36;

    fn solid(r: u8, g: u8, b: u8) -> Vec<u8> {
        [r, g, b].repeat(W * H)
    }

    fn gradient(shift: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(W * H * 3);
        for y in 0..H {
            for x in 0..W {
                let t = (((x + shift) * 255) / W) as u8;
                v.extend_from_slice(&[t, (y * 255 / H) as u8, 255 - t]);
            }
        }
        v
    }

    fn checkerboard(cell: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(W * H);
        for y in 0..H {
            for x in 0..W {
                v.push(if (x / cell + y / cell) % 2 == 0 {
                    0
                } else {
                    255
                });
            }
        }
        v
    }

    fn box_blur(src: &[u8]) -> Vec<u8> {
        let mut out = src.to_vec();
        for y in 1..H - 1 {
            for x in 1..W - 1 {
                let mut s = 0u32;
                for dy in 0..3 {
                    for dx in 0..3 {
                        s += src[(y + dy - 1) * W + (x + dx - 1)] as u32;
                    }
                }
                out[y * W + x] = (s / 9) as u8;
            }
        }
        out
    }

    #[test]
    fn histogram_is_normalized() {
        let f = FrameFeatures::from_rgb(&gradient(0), W, H);
        let sum: f32 = f.hist.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        assert_eq!(f.hist.len(), HIST_BINS);
        assert_eq!(f.luma.len(), W * H);
    }

    #[test]
    fn identical_frames_score_zero() {
        let a = FrameFeatures::from_rgb(&gradient(3), W, H);
        let s = scene_score(&a, &a.clone(), 0.5);
        assert_eq!(s.hist, 0.0);
        assert_eq!(s.spatial, 0.0);
        assert_eq!(s.combined, 0.0);
    }

    #[test]
    fn black_to_white_is_a_maximal_cut() {
        let a = FrameFeatures::from_rgb(&solid(0, 0, 0), W, H);
        let b = FrameFeatures::from_rgb(&solid(255, 255, 255), W, H);
        let s = scene_score(&a, &b, 0.5);
        assert!((s.hist - 1.0).abs() < 1e-6);
        assert!((s.spatial - 1.0).abs() < 1e-6);
        assert!((s.combined - 1.0).abs() < 1e-6);
    }

    #[test]
    fn hue_change_is_seen_by_histogram() {
        let red = FrameFeatures::from_rgb(&solid(200, 30, 30), W, H);
        let blue = FrameFeatures::from_rgb(&solid(30, 30, 200), W, H);
        assert!(histogram_distance(&red.hist, &blue.hist) > 0.99);
    }

    #[test]
    fn small_motion_scores_below_default_threshold() {
        let a = FrameFeatures::from_rgb(&gradient(0), W, H);
        let b = FrameFeatures::from_rgb(&gradient(1), W, H);
        let s = scene_score(&a, &b, 0.5);
        assert!(s.combined < 0.32, "score {s:?}");
    }

    #[test]
    fn distance_is_symmetric_and_bounded() {
        let a = FrameFeatures::from_rgb(&gradient(0), W, H);
        let b = FrameFeatures::from_rgb(&solid(10, 200, 90), W, H);
        let ab = scene_score(&a, &b, 0.4);
        let ba = scene_score(&b, &a, 0.4);
        assert!((ab.combined - ba.combined).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&ab.combined));
    }

    #[test]
    fn block_sad_handles_partial_blocks() {
        let w = 13;
        let h = 9;
        let a = vec![0u8; w * h];
        let b = vec![255u8; w * h];
        assert!((block_sad_score(&a, &b, w, h) - 1.0).abs() < 1e-6);
        assert_eq!(block_sad_score(&a, &a, w, h), 0.0);
    }

    #[test]
    fn hsv_bins_for_primaries() {
        // Black and white: no saturation, hue bin 0.
        assert_eq!(hsv_bin(0, 0, 0), 0);
        assert_eq!(hsv_bin(255, 255, 255), VAL_BINS - 1);
        // Pure red: hue 0, full saturation, full value.
        assert_eq!(hsv_bin(255, 0, 0), (SAT_BINS - 1) * VAL_BINS + VAL_BINS - 1);
        // Pure green sits a third of the way around the hue circle.
        let green = hsv_bin(0, 255, 0);
        assert_eq!(green / (SAT_BINS * VAL_BINS), HUE_BINS / 3);
    }

    /// Floating-point definition of the bins, used as a reference.
    fn hsv_bin_float(r: u8, g: u8, b: u8) -> usize {
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let delta = (max - min) as f32;

        let v_bin = (max as usize * VAL_BINS) >> 8;
        let s = if max == 0 { 0.0 } else { delta / max as f32 };
        let s_bin = ((s * SAT_BINS as f32) as usize).min(SAT_BINS - 1);

        let h_bin = if s_bin == 0 || delta == 0.0 {
            0
        } else {
            let (r, g, b) = (r as f32, g as f32, b as f32);
            let maxf = max as f32;
            let mut h = if maxf == r {
                (g - b) / delta
            } else if maxf == g {
                2.0 + (b - r) / delta
            } else {
                4.0 + (r - g) / delta
            };
            if h < 0.0 {
                h += 6.0;
            }
            ((h / 6.0 * HUE_BINS as f32) as usize).min(HUE_BINS - 1)
        };

        (h_bin * SAT_BINS + s_bin) * VAL_BINS + v_bin
    }

    #[test]
    fn integer_hsv_bins_match_the_float_definition() {
        for rgb in 0..1u32 << 24 {
            let [_, r, g, b] = rgb.to_be_bytes();
            assert_eq!(hsv_bin(r, g, b), hsv_bin_float(r, g, b), "rgb({r},{g},{b})");
        }
    }

    #[test]
    fn updated_features_match_fresh_ones() {
        let mut reused = FrameFeatures::from_rgb(&gradient(0), W, H);
        let small = &solid(10, 200, 90)[..16 * 8 * 3];
        for (rgb, w, h) in [(small, 16, 8), (&gradient(5)[..], W, H)] {
            reused.update(rgb, w, h);
            let fresh = FrameFeatures::from_rgb(rgb, w, h);
            assert_eq!((reused.width, reused.height), (w, h));
            assert_eq!(reused.hist, fresh.hist);
            assert_eq!(reused.luma, fresh.luma);
        }
    }

    #[test]
    fn laplacian_prefers_sharp_images() {
        let flat = vec![128u8; W * H];
        assert_eq!(laplacian_variance(&flat, W, H), 0.0);
        let sharp = checkerboard(4);
        let blurred = box_blur(&sharp);
        assert!(laplacian_variance(&sharp, W, H) > laplacian_variance(&blurred, W, H) * 2.0);
    }

    #[test]
    fn luma_matches_reference_points() {
        assert_eq!(luma_601(0, 0, 0), 0);
        assert_eq!(luma_601(255, 255, 255), 255);
        assert_eq!(rgb_to_luma(&[255, 0, 0, 0, 255, 0]), vec![77, 149]);
    }

    #[test]
    fn cooldown_suppresses_close_cuts() {
        let mut d = CutDetector::new(DetectorConfig {
            threshold: 0.3,
            min_scene_len: 0.5,
        });
        d.mark_start(0.0);
        assert!(!d.update(0.2, 0.9), "inside cooldown from the first frame");
        assert!(d.update(1.0, 0.9));
        assert!(!d.update(1.04, 0.9), "flash right after a cut");
        assert!(!d.update(2.0, 0.1), "below threshold");
        assert!(d.update(1.5, 0.3), "exactly at threshold and cooldown");
    }

    #[test]
    fn zero_cooldown_allows_consecutive_cuts() {
        let mut d = CutDetector::new(DetectorConfig {
            threshold: 0.3,
            min_scene_len: 0.0,
        });
        d.mark_start(0.0);
        assert!(d.update(0.04, 0.5));
        assert!(d.update(0.08, 0.5));
    }

    fn run_shots(frames: &[Vec<u8>], fps: f64, flash_len: f64) -> Vec<u64> {
        let feats: Vec<FrameFeatures> = frames
            .iter()
            .map(|f| FrameFeatures::from_rgb(f, W, H))
            .collect();
        let mut det = ShotDetector::new(
            DetectorConfig {
                threshold: 0.32,
                min_scene_len: 0.5,
            },
            0.5,
            flash_len,
        );
        let mut cuts = Vec::new();
        det.start(0.0);
        for i in 1..feats.len() {
            let s = scene_score(&feats[i - 1], &feats[i], 0.5);
            if let Some(c) = det.push(i as u64, i as f64 / fps, &feats[i - 1], &feats[i], s) {
                cuts.push(c.frame);
            }
        }
        cuts.extend(det.finish().map(|c| c.frame));
        cuts
    }

    #[test]
    fn flash_long_after_a_cut_is_discarded() {
        // 50 frames of shot A, 2 white frames, 48 more frames of A, then shot B.
        let mut frames = vec![gradient(0); 50];
        frames.extend(vec![solid(255, 255, 255); 2]);
        frames.extend(vec![gradient(0); 48]);
        frames.extend(vec![solid(20, 40, 160); 30]);
        assert_eq!(run_shots(&frames, 25.0, 0.2), vec![100]);
        // Without flash suppression the flash counts as a scene.
        assert_eq!(run_shots(&frames, 25.0, 0.0), vec![50, 100]);
    }

    #[test]
    fn cut_at_end_of_stream_is_confirmed() {
        let mut frames = vec![gradient(0); 40];
        frames.extend(vec![solid(200, 30, 30); 2]);
        assert_eq!(run_shots(&frames, 25.0, 0.2), vec![40]);
    }

    #[test]
    fn real_cut_is_kept_after_the_flash_window() {
        let mut frames = vec![gradient(0); 30];
        frames.extend(vec![solid(200, 30, 30); 30]);
        frames.extend(vec![solid(30, 200, 30); 30]);
        assert_eq!(run_shots(&frames, 25.0, 0.2), vec![30, 60]);
    }
}
