//! Path-traced reference renderer and linear-HDR golden comparison harness.
//!
//! Thin re-export of [`cosmos_render::reference`] so integration tests can
//! consume the reference path tracer, lossless AgX PNG exporter, and
//! [`SnapshotTest`] harness directly through `cosmos-test-harness`.

pub use cosmos_render::reference::*;
