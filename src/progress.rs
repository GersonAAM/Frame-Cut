//! Progress notifications, independent of how they are displayed.

/// Receives progress from [`detect_scenes`](crate::detect_scenes) (in frames) and
/// [`export_all`](crate::exporter::export_all) (in scenes).
///
/// Any `Fn(u64)` closure that is `Sync` implements it. Calls may come from
/// several threads at once, so implementations should return quickly.
pub trait ProgressReporter: Sync {
    /// Reports that `delta` more units have been processed.
    fn advance(&self, delta: u64);
}

impl<F: Fn(u64) + Sync> ProgressReporter for F {
    fn advance(&self, delta: u64) {
        self(delta)
    }
}
