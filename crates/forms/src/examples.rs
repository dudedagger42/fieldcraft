//! Values for every form, for the tests of whatever draws them.
use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_engine::schema::{self, Collection, Field, Kind, MAX_DEPTH};
use serde_json::{Map, Value, json};

#[derive(Default)]
struct Cover {
    next: BTreeMap<String, usize>,
    /// Whether the example being built took an alternative no earlier one took.
    fresh: bool,
    /// The shapes the example being built holds: each kind of field, and which side of a
    /// choice point it took ([`kind_name`] and the `Kind:side` names).
    shapes: BTreeSet<&'static str>,
}

/// A kind's name, for the shapes an example holds. Every kind is named, so a new one is a
/// shape the representative examples must draw.
fn kind_name(kind: &Kind) -> &'static str {
    match kind {
        Kind::Number { .. } => "Number",
        Kind::Integer { .. } => "Integer",
        Kind::Text => "Text",
        Kind::Path { .. } => "Path",
        Kind::Bool => "Bool",
        Kind::Choice(_) => "Choice",
        Kind::Vector { .. } => "Vector",
        Kind::Ref(_) => "Ref",
        Kind::RefList(_) => "RefList",
        Kind::RefChoices(..) => "RefChoices",
        Kind::Group(_) => "Group",
        Kind::Variants { .. } => "Variants",
        Kind::Either(_) => "Either",
        Kind::Unit => "Unit",
        Kind::Rows { .. } => "Rows",
        Kind::Labels(_) => "Labels",
        Kind::Points { .. } => "Points",
        Kind::Multi(_) => "Multi",
        Kind::NumberOrAuto { .. } => "NumberOrAuto",
        Kind::PerAxis { .. } => "PerAxis",
        Kind::Tuple { .. } => "Tuple",
        Kind::NameOr { .. } => "NameOr",
        Kind::RefText(_) => "RefText",
        Kind::RefMap { .. } => "RefMap",
        Kind::Sides(_) => "Sides",
        Kind::List { .. } => "List",
        Kind::NameOrValue { .. } => "NameOrValue",
        Kind::Topology { .. } => "Topology",
        Kind::Seq(_) => "Seq",
    }
}

impl Cover {
    fn pick(&mut self, path: &str, alternatives: usize) -> usize {
        let next = self.next.entry(path.to_owned()).or_default();
        if *next >= alternatives {
            return 0;
        }
        self.fresh = true;
        *next += 1;
        *next - 1
    }
}

/// The name the form tests offer for an item of `c`.
pub fn name_of(c: Collection) -> String {
    format!("{}1", c.label())
}

/// A valid value of every kind of field, as a script may give it, so every widget is drawn
/// with something in it; `cover` chooses the alternatives.
fn example(f: &Field, path: &str, depth: usize, cover: &mut Cover) -> Value {
    if depth > MAX_DEPTH {
        return Value::Null;
    }
    cover.shapes.insert(kind_name(&f.kind));
    match f.kind {
        Kind::Number { min, max, .. } => json!(match (min, max) {
            (Some(a), Some(b)) => (a + b) / 2.0,
            (Some(a), None) => a + 1.0,
            (None, Some(b)) => b - 1.0,
            (None, None) => 1.0,
        }),
        Kind::Integer { min, max } => json!(min.max(1).min(max)),
        Kind::Text | Kind::Path { .. } | Kind::Topology { .. } => json!("x"),
        Kind::Ref(c) => json!(name_of(c)),
        Kind::Bool => json!(true),
        Kind::Choice(options) => options.first().map_or(Value::Null, |(v, _)| json!(v)),
        Kind::Vector { labels, .. } => json!(vec![1.0; labels.len()]),
        Kind::Tuple { labels, .. } => json!(vec![1; labels.len()]),
        Kind::PerAxis { .. } => json!(1.0),
        Kind::NumberOrAuto { .. } => json!("auto"),
        Kind::RefList(c) => json!([name_of(c)]),
        Kind::RefChoices(c, options) => options.first().map_or(Value::Null, |(v, _)| json!({name_of(c): v})),
        Kind::RefText(c) => json!({name_of(c): "y"}),
        Kind::RefMap { collection, item, .. } => {
            json!({name_of(collection): example(item, &format!("{path}/{}", name_of(collection)), depth + 1, cover)})
        }
        Kind::Group(fields) => Value::Object(fields_example(fields, path, depth + 1, cover)),
        Kind::NameOr { name, fields, .. } => match cover.pick(path, 2) {
            0 => {
                cover.shapes.insert("NameOr:object");
                Value::Object(fields_example(fields, path, depth + 1, cover))
            }
            _ => {
                cover.shapes.insert("NameOr:name");
                example(name, &format!("{path}/name"), depth + 1, cover)
            }
        },
        Kind::Variants { tag, variants } => {
            let Some(v) = variants.get(cover.pick(path, variants.len())) else { return Value::Null };
            let mut o = fields_example(v.fields, &format!("{path}/{}", v.tag), depth + 1, cover);
            o.insert(tag.into(), json!(v.tag));
            Value::Object(o)
        }
        Kind::Either(options) => {
            let Some(o) = options.get(cover.pick(path, options.len())) else { return Value::Null };
            match o.kind {
                Kind::Unit => {
                    cover.shapes.insert("Either:unit");
                    json!(o.key)
                }
                _ => {
                    cover.shapes.insert("Either:value");
                    json!({o.key: example(o, &format!("{path}/{}", o.key), depth + 1, cover)})
                }
            }
        }
        Kind::Unit => json!(f.key),
        Kind::Rows { fields, .. } => json!([fields_example(fields, &format!("{path}/0"), depth + 1, cover)]),
        Kind::Labels(_) => json!([1, 2]),
        Kind::Sides(side) => json!([{"element": 1, side.key(): 1}]),
        Kind::Points { columns, .. } => json!([vec![1.0; columns.len()]]),
        Kind::Multi(options) => options.first().map_or(Value::Null, |(o, _)| json!([schema::multi_value(o)])),
        Kind::List { item, .. } => json!([example(item, &format!("{path}/0"), depth + 1, cover)]),
        Kind::NameOrValue { name, value } => match cover.pick(path, 2) {
            0 => {
                cover.shapes.insert("NameOrValue:value");
                example(value, &format!("{path}/value"), depth + 1, cover)
            }
            _ => {
                cover.shapes.insert("NameOrValue:name");
                example(name, &format!("{path}/name"), depth + 1, cover)
            }
        },
        Kind::Seq(items) => {
            json!(items.iter().enumerate().map(|(i, item)| example(item, &format!("{path}/{i}"), depth + 1, cover)).collect::<Vec<_>>())
        }
    }
}

/// A value for every field of `fields` under `path` (`depth` levels down).
fn fields_example(fields: &[Field], path: &str, depth: usize, cover: &mut Cover) -> Map<String, Value> {
    let mut o = Map::new();
    for f in fields {
        match f.kind {
            // The variant's fields sit in the parent object, beside the tag.
            Kind::Variants { tag, variants } if f.key.is_empty() => {
                cover.shapes.insert("Variants:inline");
                let at = format!("{path}/{tag}");
                if let Some(v) = variants.get(cover.pick(&at, variants.len())) {
                    o.insert(tag.into(), json!(v.tag));
                    o.extend(fields_example(v.fields, &format!("{at}/{}", v.tag), depth + 1, cover));
                }
            }
            _ => {
                o.insert(f.key.into(), example(f, &format!("{path}/{}", f.key), depth, cover));
            }
        }
    }
    o
}

/// Values for a form that, between them, take every alternative of every choice point (each
/// variant, each option, both sides of a name-or), so every kind of field it can show is
/// drawn holding a value. Each example takes at least one alternative no earlier one took,
/// and a form has finitely many, so the walk ends.
pub fn examples(fields: &[Field]) -> Vec<Map<String, Value>> {
    shaped_examples(fields).into_iter().map(|(example, _)| example).collect()
}

/// [`examples`], each with the shapes it holds.
pub(crate) fn shaped_examples(fields: &[Field]) -> Vec<(Map<String, Value>, BTreeSet<&'static str>)> {
    let mut cover = Cover::default();
    let first = fields_example(fields, "", 0, &mut cover);
    let mut all = vec![(first, std::mem::take(&mut cover.shapes))];
    loop {
        cover.fresh = false;
        let next = fields_example(fields, "", 0, &mut cover);
        let shapes = std::mem::take(&mut cover.shapes);
        if !cover.fresh {
            return all;
        }
        all.push((next, shapes));
    }
}

/// Few examples, over all commands' forms, that between them hold every shape any example
/// holds: each kind of field, both sides of every name-or, unit and valued Either options,
/// and inline variants. The trunk's no-JSON tests draw these; the heavy ones draw every
/// example of every form.
pub fn representatives() -> Vec<(&'static fieldcraft_engine::CommandSpec, Map<String, Value>)> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for c in fieldcraft_engine::commands() {
        let Some(form) = c.form else { continue };
        for (example, shapes) in shaped_examples(form) {
            if !shapes.is_subset(&seen) {
                seen.extend(shapes);
                out.push((c, example));
            }
        }
    }
    out
}
