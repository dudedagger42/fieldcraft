//! FieldCraft's design-system components: the reusable widgets the workspace screens are built
//! from, one per component of the design file's Components board, in [`crate::theme::Tokens`]
//! colours and the kit's type and spacing.
//!
//! What the kit already draws stays the kit's: the ribbon button and the tab (the kit's ribbon
//! and tab row, `crate::toolbar`), the browser row (the kit's tree rows, `crate::browser`, with
//! [`status_mark`]), the toggle (`solidcraft_ui_kit::switch_at`), the plain buttons
//! (`solidcraft_ui_kit::button`, `primary_button`) and the user's message bubble
//! (`solidcraft_ui_kit::assistant_bubble`). The rest are FieldCraft's: [`button`] in a status
//! tone, [`status_mark`], [`stage_chip`], [`feed_event`], [`command_row`],
//! [`check_row`] and [`mode_option`].
//!
//! Components draw and report clicks; what a click does, and where the caller records the
//! component's rect for `ui.inspect`, stay with the caller.

mod button;
mod feed;
mod mode;
mod stage;

pub use button::{ButtonKind, button};
pub use feed::{FeedAction, FeedEvent, check_row, command_row, feed_event};
pub use mode::mode_option;
pub use stage::{STAGE_CHIP, stage_chip, status_mark};

use egui::Color32;

use crate::theme::Tokens;

/// A status a component shows: the Study feed's done, outdated and blocked events and their checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Ok,
    Warning,
    Error,
}

impl Tone {
    /// Its colour: borders, marks and toned buttons.
    pub fn colour(self, t: &Tokens) -> Color32 {
        match self {
            Tone::Ok => t.ok,
            Tone::Warning => t.warm,
            Tone::Error => t.error,
        }
    }

    /// Its wash: behind badges and check rows.
    pub fn wash(self, t: &Tokens) -> Color32 {
        match self {
            Tone::Ok => t.ok_soft,
            Tone::Warning => t.warm_soft,
            Tone::Error => t.error_soft,
        }
    }
}

#[cfg(test)]
pub(crate) use fieldcraft_forms::test_support;
