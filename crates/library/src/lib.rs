//! FieldCraft inside another program.
//!
//! A host depends on this crate alone, at one revision, and gets the command engine, the model, the
//! geometry boundary and the display meshes. It leaves out what a host has itself: a window, the
//! updater, the samples built by SolidCraft's command engine, and the choice of kernel features.
//!
//! The host hands over a design it has already evaluated
//! ([`geometry::Design::from_evaluated`]), sets it as [`engine::Session::design`], and runs the same
//! commands FieldCraft's own app runs ([`engine::Session::execute`]). Run long commands on a thread
//! of the host's, on a session of their own, under [`model::progress::scoped`]: that is where they
//! report their stage and see a cancel.
//!
//! A solve can also run in a process of its own: [`geometry::Design::body_data`] gives a body as plain
//! data and [`geometry::Design::from_bodies`] takes it on the other side. A solver that aborts or runs
//! out of memory then leaves the host as it was, and its threads and memory go with it.
//!
//! With the feature `forms`, `forms` draws a command's form in an egui window of the host's.
#![forbid(unsafe_code)]

pub use fieldcraft_engine as engine;
#[cfg(feature = "forms")]
pub use fieldcraft_forms as forms;
pub use fieldcraft_geometry as geometry;
pub use fieldcraft_lbm as lbm;
pub use fieldcraft_model as model;
pub use fieldcraft_render as render;
