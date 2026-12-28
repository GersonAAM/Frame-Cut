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
//! [`ShotDetector`] layers flash suppression and optional gradual-transition
//! (fade / dissolve) detection on top of it.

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

/// Minimum spacing (in seconds) between lookback checkpoints stored for gradual
/// transition detection.
const CHECKPOINT_INTERVAL: f64 = 0.08;
/// Minimum consecutive-frame score counted as active progression toward a gradual
/// transition. Filters out bit-exact or near-identical stationary frames.
const MIN_STEP_ACTIVITY: f32 = 0.004;
/// Minimum number of sub-threshold active steps required before a window change
/// can be treated as a gradual transition rather than a single jump.
const MIN_TRANSITION_STEPS: u64 = 3;
/// Maximum consecutive-frame score considered visually settled after a dissolve.
const SETTLE_STEP_MAX: f32 = 0.015;
/// Consecutive settled frames needed to finalize a gradual transition once its
/// distance from the pre-transition anchor stops climbing.
const SETTLE_FRAMES: u8 = 2;
/// Time (in seconds) without further departure from the pre-transition anchor
/// after which a gradual transition is finalized even if the new shot has motion.
const SETTLE_PLATEAU_SECS: f64 = 0.25;
/// Hard cap (in seconds) on how long a triggered gradual transition may wait to settle.
const MAX_SETTLE_SECS: f64 = 1.5;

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

/// Coarse regional luma difference over macro-blocks sized proportionally to the
/// frame (`~1/4` of the shorter side, at least `2 * BLOCK_SIZE`).
///
/// Unlike [`block_sad_score`], which compares individual pixels inside 8x8 blocks
/// to catch 1-frame hard cuts, comparing macro-block mean brightness ignores
/// high-frequency texture shifts from camera shake or gentle pans across a
/// multi-second window while reacting strongly to fades, dissolves, and layout changes.
pub fn macro_block_score(a: &[u8], b: &[u8], width: usize, height: usize) -> f32 {
    assert_eq!(a.len(), width * height);
    assert_eq!(b.len(), width * height);
    if width == 0 || height == 0 {
        return 0.0;
    }

    let side = (width.min(height) / 4).max(BLOCK_SIZE * 2);
    let blocks_x = width.div_ceil(side);
    let blocks_y = height.div_ceil(side);
    let mut total = 0.0f32;

    for by in 0..blocks_y {
        let y0 = by * side;
        let y1 = (y0 + side).min(height);
        let rows_a = &a[y0 * width..y1 * width];
        let rows_b = &b[y0 * width..y1 * width];
        for bx in 0..blocks_x {
            let x0 = bx * side;
            let x1 = (x0 + side).min(width);
            let mut sum_a = 0u32;
            let mut sum_b = 0u32;
            for (ra, rb) in rows_a.chunks_exact(width).zip(rows_b.chunks_exact(width)) {
                sum_a += ra[x0..x1].iter().map(|&v| v as u32).sum::<u32>();
                sum_b += rb[x0..x1].iter().map(|&v| v as u32).sum::<u32>();
            }
            let area = ((y1 - y0) * (x1 - x0)) as f32;
            let diff = sum_a.abs_diff(sum_b) as f32 / (area * 255.0);
            total += (diff / BLOCK_SATURATION).min(1.0);
        }
    }

    total / (blocks_x * blocks_y) as f32
}

/// Windowed hybrid score between a lookback anchor and the current frame, in `[0, 1]`.
/// Uses [`macro_block_score`] for the spatial term so gradual camera drift over the
/// window does not saturate fine 8x8 blocks.
pub fn transition_score(prev: &FrameFeatures, cur: &FrameFeatures, hist_weight: f32) -> ScoreParts {
    let w = hist_weight.clamp(0.0, 1.0);
    let hist = histogram_distance(&prev.hist, &cur.hist);
    let spatial = macro_block_score(&prev.luma, &cur.luma, cur.width, cur.height);
    ScoreParts {
        hist,
        spatial,
        combined: (w * hist + (1.0 - w) * spatial).clamp(0.0, 1.0),
    }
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

/// Maximum mean luma (0-255) for a low-contrast frame to be treated as black/dark blank.
/// Covers both full-range black (0) and limited-range BT.601 black (16) plus compression noise.
pub const BLANK_DARK_MEAN_MAX: f32 = 20.0;
/// Maximum luma standard deviation for a dark frame to count as blank rather than a
/// low-key shot or title card on a black background.
pub const BLANK_DARK_STDDEV_MAX: f32 = 10.0;
/// Maximum luma standard deviation for any frame to count as completely flat/featureless.
pub const BLANK_FLAT_STDDEV_MAX: f32 = 2.5;

/// Brightness summary of a grayscale luma plane, in `[0, 255]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumaStats {
    pub mean: f32,
    pub stddev: f32,
}

/// Computes the mean brightness and standard deviation of a luma plane.
pub fn luma_stats(gray: &[u8]) -> LumaStats {
    if gray.is_empty() {
        return LumaStats {
            mean: 0.0,
            stddev: 0.0,
        };
    }
    let mut sum: u64 = 0;
    let mut sum_sq: u64 = 0;
    for &y in gray {
        let v = y as u64;
        sum += v;
        sum_sq += v * v;
    }
    let n = gray.len() as f64;
    let mean = sum as f64 / n;
    let var = (sum_sq as f64 / n - mean * mean).max(0.0);
    LumaStats {
        mean: mean as f32,
        stddev: var.sqrt() as f32,
    }
}

/// Returns `true` when `gray` is a near-black or completely flat/empty frame with no
/// meaningful visual detail (while keeping dark shots or title text on black backgrounds).
pub fn is_blank_luma(gray: &[u8]) -> bool {
    if gray.is_empty() {
        return true;
    }
    let stats = luma_stats(gray);
    stats.stddev <= BLANK_FLAT_STDDEV_MAX
        || (stats.mean <= BLANK_DARK_MEAN_MAX && stats.stddev <= BLANK_DARK_STDDEV_MAX)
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
        score >= self.cfg.threshold && self.accept_at(pts)
    }

    /// Accepts a validated cut at `pts` if it respects `min_scene_len`.
    pub fn accept_at(&mut self, pts: f64) -> bool {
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
    /// Score against `reference` below which the cut is discarded as a flash.
    revert_threshold: f32,
    /// Cooldown reference before this cut was accepted.
    previous_last_cut: Option<f64>,
}

#[derive(Debug, Clone)]
struct Checkpoint {
    pts: f64,
    features: FrameFeatures,
    active_before: u64,
}

#[derive(Debug, Clone)]
struct SettlingTransition {
    /// Pre-transition reference frame from the outgoing shot.
    anchor: FrameFeatures,
    /// Timestamp when the window score first reached `transition_threshold`.
    triggered_pts: f64,
    /// Latest frame where the transition was still moving away from `anchor`.
    candidate_frame: u64,
    candidate_pts: f64,
    candidate_score: ScoreParts,
    /// Peak `transition_score` from `anchor` observed so far.
    peak_from_anchor: f32,
    /// Timestamp when `peak_from_anchor` was last advanced.
    plateau_since_pts: f64,
    /// Consecutive low-delta frames after the transition plateaued.
    stable_frames: u8,
}

/// Tracks multi-frame fades, dissolves, and wipes across a sliding temporal window.
#[derive(Debug, Clone)]
struct TransitionTracker {
    /// Windowed hybrid score (`0.0..=1.0`) needed to trigger a gradual transition.
    threshold: f32,
    /// Maximum lookback duration in seconds.
    window_len: f64,
    /// Sampled lookback frames from the current scene, oldest first.
    history: std::collections::VecDeque<Checkpoint>,
    /// Recycled `FrameFeatures` buffers to avoid per-checkpoint allocations.
    spare: Vec<FrameFeatures>,
    /// Cumulative count of sub-threshold active steps in the current scene.
    active_count: u64,
    /// Active transition waiting to finish settling onto the incoming shot.
    settling: Option<SettlingTransition>,
}

impl TransitionTracker {
    fn from_sensitivity(sensitivity: f32) -> Option<Self> {
        let s = sensitivity.clamp(0.0, 1.0);
        if s <= 0.0 {
            return None;
        }
        // Higher sensitivity lowers the required window score (0.85 -> 0.25) and
        // widens the lookback horizon (0.75s -> 2.25s) for slower dissolves.
        let threshold = 0.85 - 0.60 * s;
        let window_len = 0.75 + 1.50 * s as f64;
        Some(Self {
            threshold,
            window_len,
            history: std::collections::VecDeque::with_capacity(32),
            spare: Vec::new(),
            active_count: 0,
            settling: None,
        })
    }

    fn revert_threshold(&self) -> f32 {
        self.threshold * 0.65
    }

    fn clone_into_spare(&mut self, src: &FrameFeatures) -> FrameFeatures {
        if let Some(mut buf) = self.spare.pop() {
            buf.width = src.width;
            buf.height = src.height;
            buf.hist = src.hist;
            buf.luma.clear();
            buf.luma.extend_from_slice(&src.luma);
            buf
        } else {
            src.clone()
        }
    }

    fn reset(&mut self) {
        while let Some(cp) = self.history.pop_front() {
            self.spare.push(cp.features);
        }
        if let Some(s) = self.settling.take() {
            self.spare.push(s.anchor);
        }
        self.active_count = 0;
    }

    fn reset_to(&mut self, pts: f64, features: &FrameFeatures) {
        self.reset();
        self.record_checkpoint(pts, features);
    }

    fn evict_expired(&mut self, pts: f64) {
        while self
            .history
            .front()
            .is_some_and(|cp| pts - cp.pts > self.window_len + 1e-6)
        {
            if let Some(cp) = self.history.pop_front() {
                self.spare.push(cp.features);
            }
        }
    }

    fn record_checkpoint(&mut self, pts: f64, features: &FrameFeatures) {
        let should_push = self
            .history
            .back()
            .is_none_or(|last| pts - last.pts + 1e-6 >= CHECKPOINT_INTERVAL);
        if should_push {
            let copied = self.clone_into_spare(features);
            self.history.push_back(Checkpoint {
                pts,
                features: copied,
                active_before: self.active_count,
            });
        }
    }

    /// Evaluates `cur` for an ongoing or newly triggered gradual transition.
    /// Returns `(Cut, anchor)` once the incoming shot has settled.
    fn update(
        &mut self,
        frame: u64,
        pts: f64,
        cur: &FrameFeatures,
        step_score: ScoreParts,
        hard_threshold: f32,
        hist_weight: f32,
    ) -> Option<(Cut, FrameFeatures)> {
        self.evict_expired(pts);

        let is_sub_threshold_step =
            step_score.combined >= MIN_STEP_ACTIVITY && step_score.combined < hard_threshold;
        if is_sub_threshold_step {
            self.active_count += 1;
        }

        if let Some(mut settling) = self.settling.take() {
            let from_anchor = transition_score(&settling.anchor, cur, hist_weight);
            if from_anchor.combined < self.revert_threshold() {
                // Returned toward the outgoing shot (brief occlusion or slow flash).
                self.spare.push(settling.anchor);
                self.record_checkpoint(pts, cur);
                return None;
            }

            if from_anchor.combined > settling.peak_from_anchor + 0.002 {
                settling.peak_from_anchor = from_anchor.combined;
                settling.plateau_since_pts = pts;
                settling.candidate_frame = frame;
                settling.candidate_pts = pts;
                settling.candidate_score = scene_score(&settling.anchor, cur, hist_weight);
                settling.stable_frames = 0;
                self.settling = Some(settling);
                return None;
            }

            let at_peak = from_anchor.combined + 0.005 >= settling.peak_from_anchor;
            if at_peak && step_score.combined >= SETTLE_STEP_MAX {
                settling.candidate_frame = frame;
                settling.candidate_pts = pts;
                settling.candidate_score = scene_score(&settling.anchor, cur, hist_weight);
            }

            let holding_near_peak = from_anchor.combined + 0.06 >= settling.peak_from_anchor;
            if step_score.combined < SETTLE_STEP_MAX && holding_near_peak {
                settling.stable_frames = settling.stable_frames.saturating_add(1);
            } else {
                settling.stable_frames = 0;
            }

            let settled = settling.stable_frames >= SETTLE_FRAMES
                || (holding_near_peak
                    && pts - settling.plateau_since_pts + 1e-6 >= SETTLE_PLATEAU_SECS)
                || pts - settling.triggered_pts + 1e-6 >= MAX_SETTLE_SECS;
            if settled {
                let cut = Cut {
                    frame: settling.candidate_frame,
                    pts: settling.candidate_pts,
                    score: settling.candidate_score,
                };
                return Some((cut, settling.anchor));
            }

            self.settling = Some(settling);
            return None;
        }

        if is_sub_threshold_step && !self.history.is_empty() {
            // Check the oldest anchor in the window (fullest transition span) and
            // the midpoint anchor (in case earlier motion preceded a shorter dissolve).
            let mid = self.history.len() / 2;
            let candidates = if mid == 0 {
                [Some(0), None]
            } else {
                [Some(0), Some(mid)]
            };

            let mut best: Option<(usize, ScoreParts)> = None;
            for idx in candidates.into_iter().flatten() {
                let cp = &self.history[idx];
                if self.active_count - cp.active_before < MIN_TRANSITION_STEPS {
                    continue;
                }
                let s = transition_score(&cp.features, cur, hist_weight);
                if s.combined >= self.threshold
                    && best.is_none_or(|(_, prev_best)| s.combined > prev_best.combined)
                {
                    best = Some((idx, s));
                }
            }

            if let Some((idx, win_score)) = best {
                let anchor_src = self.history[idx].features.clone();
                let candidate_score = scene_score(&anchor_src, cur, hist_weight);
                self.settling = Some(SettlingTransition {
                    anchor: anchor_src,
                    triggered_pts: pts,
                    candidate_frame: frame,
                    candidate_pts: pts,
                    candidate_score,
                    peak_from_anchor: win_score.combined,
                    plateau_since_pts: pts,
                    stable_frames: 0,
                });
                return None;
            }
        }

        self.record_checkpoint(pts, cur);
        None
    }

    fn finish(&mut self) -> Option<Cut> {
        self.settling.take().map(|s| Cut {
            frame: s.candidate_frame,
            pts: s.candidate_pts,
            score: s.candidate_score,
        })
    }
}

/// Full detection state machine: threshold and cooldown ([`CutDetector`]),
/// flash suppression, and optional gradual-transition (fade / dissolve) detection.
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
    transitions: Option<TransitionTracker>,
}

impl ShotDetector {
    pub fn new(cfg: DetectorConfig, hist_weight: f32, flash_len: f64) -> Self {
        Self {
            cooldown: CutDetector::new(cfg),
            threshold: cfg.threshold,
            hist_weight,
            flash_len: flash_len.max(0.0),
            pending: None,
            transitions: None,
        }
    }

    /// Enables gradual-transition (fade / dissolve) detection with sensitivity
    /// in `0.0..=1.0` (`0.0` disables it; higher values detect subtler or slower
    /// transitions).
    pub fn with_transition_sensitivity(mut self, sensitivity: f32) -> Self {
        self.transitions = TransitionTracker::from_sensitivity(sensitivity);
        self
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
        // Seed the lookback buffer with frame 0 on the first transition pair.
        if let Some(tracker) = &mut self.transitions {
            if tracker.history.is_empty() && tracker.settling.is_none() && frame == 1 {
                if let Some(start_pts) = self.cooldown.last_cut() {
                    tracker.record_checkpoint(start_pts, prev);
                }
            }
        }

        let mut confirmed = None;

        if let Some(pending) = &self.pending {
            if pts - pending.cut.pts > self.flash_len + 1e-6 {
                let p = self.pending.take().expect("pending cut exists");
                confirmed = Some(p.cut);
            } else if scene_score(&pending.reference, cur, self.hist_weight).combined
                < pending.revert_threshold
            {
                // Back to the previous shot: it was a flash.
                let pending = self.pending.take().expect("pending cut exists");
                self.cooldown.restore(pending.previous_last_cut);
                if let Some(tracker) = &mut self.transitions {
                    // Purge any flash frames and re-anchor lookback on the restored shot.
                    tracker.reset_to(pts, cur);
                }
                return None;
            }
        }

        let is_hard_step = score.combined >= self.threshold;
        if is_hard_step {
            let previous_last_cut = self.cooldown.last_cut();
            // If a gradual transition was settling earlier than this hard cut,
            // confirm it first when separated by `min_scene_len`; otherwise let the
            // hard cut supersede it.
            if let Some(tracker) = &mut self.transitions {
                if let Some(grad_cut) = tracker.finish() {
                    if pts - grad_cut.pts + 1e-6 >= self.cooldown.cfg.min_scene_len
                        && self.cooldown.accept_at(grad_cut.pts)
                    {
                        if let Some(p) = self.pending.take() {
                            confirmed = Some(p.cut);
                        }
                        if confirmed.is_none() {
                            confirmed = Some(grad_cut);
                        }
                    }
                }
            }

            let previous_after_grad = self.cooldown.last_cut();
            if self.cooldown.update(pts, score.combined) {
                if let Some(tracker) = &mut self.transitions {
                    tracker.reset_to(pts, cur);
                }
                let cut = Cut { frame, pts, score };
                if self.flash_len <= 0.0 && confirmed.is_none() {
                    return Some(cut);
                }
                if let Some(p) = self.pending.take() {
                    confirmed = Some(p.cut);
                }
                self.pending = Some(PendingCut {
                    cut,
                    reference: prev.clone(),
                    revert_threshold: self.threshold,
                    previous_last_cut: if confirmed.is_some() {
                        previous_after_grad
                    } else {
                        previous_last_cut
                    },
                });
            } else if self.pending.is_none() {
                // Hard cut suppressed by `min_scene_len`: reset lookback to the new
                // shot so it does not re-trigger later as a fake gradual transition.
                if let Some(tracker) = &mut self.transitions {
                    tracker.reset_to(pts, cur);
                }
            }

            return confirmed;
        }

        // Only track gradual transitions while no cut is awaiting flash confirmation.
        if self.pending.is_none() {
            if let Some(tracker) = &mut self.transitions {
                if let Some((cut, anchor)) = tracker.update(
                    frame,
                    pts,
                    cur,
                    score,
                    self.threshold,
                    self.hist_weight,
                ) {
                    let previous_last_cut = self.cooldown.last_cut();
                    let revert_threshold = tracker.revert_threshold().min(self.threshold);
                    tracker.reset_to(pts, cur);
                    if self.cooldown.accept_at(cut.pts) {
                        if confirmed.is_none()
                            && (self.flash_len <= 0.0 || pts - cut.pts > self.flash_len + 1e-6)
                        {
                            return Some(cut);
                        }
                        self.pending = Some(PendingCut {
                            cut,
                            reference: anchor,
                            revert_threshold,
                            previous_last_cut,
                        });
                    }
                }
            }
        }

        confirmed
    }

    /// Confirms a cut still pending at the end of the stream.
    pub fn finish(&mut self) -> Option<Cut> {
        if let Some(p) = self.pending.take() {
            if let Some(tracker) = &mut self.transitions {
                tracker.reset();
            }
            return Some(p.cut);
        }
        if let Some(tracker) = &mut self.transitions {
            if let Some(cut) = tracker.finish() {
                tracker.reset();
                if self.cooldown.accept_at(cut.pts) {
                    return Some(cut);
                }
            }
        }
        None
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
    fn blank_detection_distinguishes_black_and_flat_from_title_cards() {
        let black = vec![0u8; W * H];
        let tv_black = vec![16u8; W * H];
        let white_flat = vec![245u8; W * H];
        assert!(is_blank_luma(&black));
        assert!(is_blank_luma(&tv_black));
        assert!(is_blank_luma(&white_flat));

        // 2% bright pixels on a black background (like small title text or a spotlight)
        // must NOT be treated as blank.
        let mut title_on_black = vec![0u8; W * H];
        for px in title_on_black.iter_mut().take((W * H) / 50) {
            *px = 220;
        }
        assert!(!is_blank_luma(&title_on_black));
        assert!(!is_blank_luma(&checkerboard(4)));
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

    fn blend(a: &[u8], b: &[u8], alpha: f32) -> Vec<u8> {
        let t = alpha.clamp(0.0, 1.0);
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x as f32 * (1.0 - t) + y as f32 * t).round() as u8)
            .collect()
    }

    fn shifted_checkerboard_rgb(cell: usize, shift_x: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(W * H * 3);
        for y in 0..H {
            for x in 0..W {
                let c = if ((x + shift_x) / cell + y / cell) % 2 == 0 {
                    30
                } else {
                    225
                };
                v.extend_from_slice(&[c, c, c]);
            }
        }
        v
    }

    fn run_shots_with_transitions(
        frames: &[Vec<u8>],
        fps: f64,
        flash_len: f64,
        sensitivity: f32,
    ) -> Vec<Cut> {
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
        )
        .with_transition_sensitivity(sensitivity);
        let mut cuts = Vec::new();
        det.start(0.0);
        for i in 1..feats.len() {
            let s = scene_score(&feats[i - 1], &feats[i], 0.5);
            if let Some(c) = det.push(i as u64, i as f64 / fps, &feats[i - 1], &feats[i], s) {
                cuts.push(c);
            }
        }
        cuts.extend(det.finish());
        cuts
    }

    #[test]
    fn cross_dissolve_is_detected_and_lands_on_clean_shot() {
        let shot_a = gradient(0);
        let shot_b = solid(30, 190, 60);
        let mut frames = vec![shot_a.clone(); 30];
        let dissolve_len = 25;
        for step in 1..=dissolve_len {
            frames.push(blend(&shot_a, &shot_b, step as f32 / dissolve_len as f32));
        }
        frames.extend(vec![shot_b; 25]);

        // Every consecutive-frame score stays under 0.32, so sensitivity 0 misses it.
        assert!(run_shots_with_transitions(&frames, 25.0, 0.2, 0.0).is_empty());

        let cuts = run_shots_with_transitions(&frames, 25.0, 0.2, 0.5);
        assert_eq!(cuts.len(), 1, "cuts: {cuts:?}");
        // Frame 54 is where alpha reaches 1.0 (first clean frame of shot B).
        assert!(
            (53..=55).contains(&cuts[0].frame),
            "expected clean post-dissolve frame near 54, got {}",
            cuts[0].frame
        );
        assert!(cuts[0].score.combined > 0.7, "score: {:?}", cuts[0].score);
    }

    #[test]
    fn fade_out_and_fade_in_are_detected() {
        let shot_a = gradient(0);
        // Dark low-luma frame with natural pixel spread so individual fade steps stay
        // below the single-frame hard-cut threshold.
        let black = blend(&gradient(12), &solid(0, 0, 0), 0.88);
        let mut shot_b = Vec::with_capacity(W * H * 3);
        for y in 0..H {
            for x in 0..W {
                shot_b.extend_from_slice(&[
                    (40 + y * 200 / H) as u8,
                    (180 - x * 120 / W) as u8,
                    35 + (x % 25) as u8,
                ]);
            }
        }

        let mut frames = vec![shot_a.clone(); 25];
        for step in 1..=24 {
            frames.push(blend(&shot_a, &black, step as f32 / 24.0));
        }
        frames.extend(vec![black.clone(); 20]);
        for step in 1..=24 {
            frames.push(blend(&black, &shot_b, step as f32 / 24.0));
        }
        frames.extend(vec![shot_b; 25]);

        assert!(run_shots_with_transitions(&frames, 25.0, 0.2, 0.0).is_empty());

        let cuts = run_shots_with_transitions(&frames, 25.0, 0.2, 0.5);
        let cut_frames: Vec<u64> = cuts.iter().map(|c| c.frame).collect();
        assert_eq!(cut_frames.len(), 2, "cuts: {cut_frames:?}");
        assert!((47..=50).contains(&cut_frames[0]), "fade-out cut: {cut_frames:?}");
        assert!((91..=94).contains(&cut_frames[1]), "fade-in cut: {cut_frames:?}");
    }

    #[test]
    fn higher_sensitivity_catches_subtler_dissolves() {
        let shot_a = gradient(0);
        // Partial blend produces a moderate palette/luma shift (~0.45 total distance)
        // that is below low sensitivity (0.73) but above high sensitivity (0.31).
        let shot_b = blend(&shot_a, &solid(60, 160, 90), 0.5);
        let mut frames = vec![shot_a.clone(); 25];
        for step in 1..=20 {
            frames.push(blend(&shot_a, &shot_b, step as f32 / 20.0));
        }
        frames.extend(vec![shot_b; 25]);

        assert!(
            run_shots_with_transitions(&frames, 25.0, 0.2, 0.2).is_empty(),
            "low sensitivity should ignore subtle dissolve"
        );
        assert_eq!(
            run_shots_with_transitions(&frames, 25.0, 0.2, 0.9).len(),
            1,
            "high sensitivity should catch subtle dissolve"
        );
    }

    #[test]
    fn steady_texture_drift_does_not_false_trigger() {
        // Panning an 8x8 checkerboard by 1 px/frame saturates pixel-wise 8x8 block SAD
        // after 8 frames, while macro-block mean brightness and histogram stay stable.
        let frames: Vec<Vec<u8>> = (0..40).map(|i| shifted_checkerboard_rgb(8, i)).collect();
        let f0 = FrameFeatures::from_rgb(&frames[0], W, H);
        let f8 = FrameFeatures::from_rgb(&frames[8], W, H);
        assert!(block_sad_score(&f0.luma, &f8.luma, W, H) > 0.9);
        assert!(macro_block_score(&f0.luma, &f8.luma, W, H) < 0.2);

        assert!(run_shots_with_transitions(&frames, 25.0, 0.2, 0.5).is_empty());
    }

    #[test]
    fn brief_gradual_occlusion_returning_to_shot_is_discarded() {
        let shot_a = gradient(0);
        let dark = solid(10, 15, 25);
        let mut frames = vec![shot_a.clone(); 30];
        // 12-frame gradual darkening (up to 85% occluded, crossing transition_threshold > 0.55
        // while keeping every step < 0.32) followed by 12-frame return (0.96s > flash_len).
        for step in 1..=12 {
            frames.push(blend(&shot_a, &dark, (step as f32 / 12.0) * 0.85));
        }
        for step in (0..12).rev() {
            frames.push(blend(&shot_a, &dark, (step as f32 / 12.0) * 0.85));
        }
        frames.extend(vec![shot_a; 30]);

        let peak = FrameFeatures::from_rgb(&frames[42], W, H);
        let base = FrameFeatures::from_rgb(&frames[0], W, H);
        assert!(transition_score(&base, &peak, 0.5).combined > 0.55);
        assert!(run_shots_with_transitions(&frames, 25.0, 0.2, 0.5).is_empty());
    }

    #[test]
    fn flash_is_still_discarded_with_transitions_enabled() {
        let mut frames = vec![gradient(0); 50];
        frames.extend(vec![solid(255, 255, 255); 2]);
        frames.extend(vec![gradient(0); 48]);
        frames.extend(vec![solid(20, 40, 160); 30]);

        for sens in [0.5, 1.0] {
            let cuts: Vec<u64> = run_shots_with_transitions(&frames, 25.0, 0.2, sens)
                .into_iter()
                .map(|c| c.frame)
                .collect();
            assert_eq!(cuts, vec![100], "sensitivity {sens}");
        }
    }

    #[test]
    fn hard_cut_inside_cooldown_does_not_refire_as_gradual_transition() {
        // Hard cut at frame 5 (0.20s < min_scene_len 0.50s) is suppressed by cooldown;
        // minor motion later in shot B must not resurrect it via lookback to shot A.
        let mut frames = vec![gradient(0); 5];
        for i in 0..40 {
            frames.push(solid(200, 30 + (i % 6) as u8, 30));
        }
        assert!(run_shots_with_transitions(&frames, 25.0, 0.2, 0.8).is_empty());
    }
}
