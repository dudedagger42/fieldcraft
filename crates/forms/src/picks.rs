//! The geometry selected in the view, as a form's Pick takes it.
use fieldcraft_model::GeometryRef;
use fieldcraft_model::geometry::Entity;

/// What a view's selection holds of geometry; everything else in it is left out.
pub trait GeometryPicks {
    fn geometry(&self) -> Box<dyn Iterator<Item = &GeometryRef> + '_>;
}

impl GeometryPicks for Vec<GeometryRef> {
    fn geometry(&self) -> Box<dyn Iterator<Item = &GeometryRef> + '_> {
        Box::new(self.iter())
    }
}

/// The selected geometry faces as `(body, face)` name pairs.
pub fn geometry_face_refs(selection: &dyn GeometryPicks) -> impl Iterator<Item = (&str, &str)> {
    selection.geometry().filter_map(|g| match &g.entity {
        Entity::Face(face) => Some((g.body.as_str(), face.as_str())),
        _ => None,
    })
}

/// The one selected design entity of `kind` (`face`, `edge` or `vertex`), of `body` when given,
/// as its body and persistent name: what a name field's Pick fills in (a face of a set's
/// geometry row, the face an absorption goes into). `None` when none, or more than one, is
/// selected: the form does not guess which.
pub fn topology_name(selection: &dyn GeometryPicks, kind: &str, body: Option<&str>) -> Option<(String, String)> {
    let named = |g: &GeometryRef| g.entity.name().map(|n| (g.body.clone(), n.to_string()));
    let mut found = selection.geometry().filter(|g| g.entity.kind() == kind && body.is_none_or(|b| b == g.body)).filter_map(named);
    let first = found.next()?;
    found.next().is_none().then_some(first)
}
