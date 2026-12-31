//! What the forms and the cards around them share: the width, small labels, a row of options.
use egui::RichText;
use solidcraft_ui_kit as kit;
use solidcraft_ui_kit::type_face;

/// The left column's width while a form stands in it (the approved "Where a form opens" screen).
pub const FORM_WIDTH: f32 = 280.0;

/// The width inside a card's border and body margins, where a form's fields are laid out (the
/// tests draw fields at it). Fields wider than this would widen the card past [`FORM_WIDTH`].
pub fn inner_width() -> f32 {
    let t = solidcraft_theme::Tokens::get();
    FORM_WIDTH - 2.0 * (t.space_12 + t.primary_border(t.dialog_border).width)
}

/// The label font at `size`: the kit's semibold once the context has it (fonts set with [`apply`]
/// take effect from the next pass), the default proportional font until then.
pub fn label_font(ctx: &egui::Context, size: f32) -> egui::FontId {
    let font = type_face::semibold(size);
    if ctx.fonts(|f| f.families().contains(&font.family)) { font } else { egui::FontId::proportional(size) }
}

/// A row's small label, on its own line above the row.
pub fn small_label(ui: &mut egui::Ui, text: &str) {
    let k = solidcraft_theme::Tokens::get();
    ui.label(RichText::new(text).size(k.font_small).color(k.text_dim));
}

/// A row of options under its small label: `labels`, the one at `index` highlighted; the one
/// clicked, if any.
pub fn options_row(ui: &mut egui::Ui, label: &str, labels: &[&str], targets: &[&str], index: usize) -> Option<usize> {
    small_label(ui, label);
    let mut chosen = index;
    let enabled = vec![true; labels.len()];
    let config = kit::Segments { targets, enabled: &enabled, small: true, intrinsic: true, ..Default::default() };
    let id = targets.first().copied().unwrap_or(label);
    let clicked = ui.push_id(id, |ui| kit::segmented(ui, &mut chosen, labels, config)).inner;
    (clicked && chosen != index).then_some(chosen)
}

/// A command's name as people see it (its label).
pub fn command_label(id: &str) -> &str {
    fieldcraft_engine::find_command(id).map_or(id, |c| c.label)
}
