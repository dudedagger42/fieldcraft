//! One frame of a widget, and what it painted.
use egui::{Context, Event, PointerButton, Pos2, RawInput, Rect, Shape, Ui, epaint::RectShape, vec2};

/// One frame `width` × 800 points wide with `events`, `draw` inside it; the shapes it painted.
pub fn frame(ctx: &Context, width: f32, events: Vec<Event>, draw: impl FnOnce(&mut Ui)) -> Vec<Shape> {
    let raw = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 800.0))), events, ..Default::default() };
    let mut draw = Some(draw);
    let mut out = ctx.run_ui(raw, |ui| {
        if let Some(draw) = draw.take() {
            draw(ui);
        }
    });
    out.textures_delta.clear();
    out.shapes.into_iter().map(|c| c.shape).collect()
}

/// A primary click at `at`: move, press, release.
pub fn click(at: Pos2) -> Vec<Event> {
    let modifiers = egui::Modifiers::default();
    vec![
        Event::PointerMoved(at),
        Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: true, modifiers },
        Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers },
    ]
}

/// The shapes with every nested `Shape::Vec` opened, in paint order.
pub fn flat(shapes: &[Shape]) -> Vec<Shape> {
    let mut out = Vec::new();
    open(shapes, &mut out);
    out
}

fn open(shapes: &[Shape], out: &mut Vec<Shape>) {
    for s in shapes {
        match s {
            Shape::Vec(v) => open(v, out),
            other => out.push(other.clone()),
        }
    }
}

/// Every rectangle the shapes paint, in order.
pub fn rects(shapes: &[Shape]) -> Vec<RectShape> {
    flat(shapes).into_iter().filter_map(|s| if let Shape::Rect(r) = s { Some(r) } else { None }).collect()
}

/// Every text the shapes draw, in order.
pub fn texts(shapes: &[Shape]) -> Vec<String> {
    flat(shapes).into_iter().filter_map(|s| if let Shape::Text(t) = s { Some(t.galley.text().to_string()) } else { None }).collect()
}
