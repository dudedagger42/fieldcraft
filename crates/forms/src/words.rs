//! Values as people read them: numbers rounded and grouped, and a JSON value in words.
use serde_json::Value;

/// Significant digits of the numbers the results show.
const DIGITS: i32 = 4;
/// Magnitudes written as plain decimals; others in scientific notation.
const PLAIN: std::ops::Range<f64> = 1e-3..1e6; // unit-factors: magnitudes of a written number

/// A number as the results show it (legend, probe, reaction sums, solve summary): four
/// significant digits, thousands separators, scientific notation when very large or small.
pub fn number(v: f64) -> String {
    if v.is_infinite() {
        // A factor of safety where nothing is stressed.
        return if v > 0.0 { "∞" } else { "-∞" }.into();
    }
    if v.is_nan() {
        return "—".into();
    }
    let a = v.abs();
    if a == 0.0 {
        return "0".into();
    }
    if !PLAIN.contains(&a) {
        return format!("{:.*e}", (DIGITS - 1) as usize, v);
    }
    let decimals = (DIGITS - 1 - a.log10().floor() as i32).clamp(0, 6) as usize;
    let text = format!("{v:.decimals$}");
    // Rounding can make it -0.000.
    if text.trim_start_matches('-').chars().all(|c| c == '0' || c == '.') {
        return "0".into();
    }
    let (sign, digits) = text.strip_prefix('-').map_or(("", text.as_str()), |d| ("-", d));
    let (whole, fraction) = digits.split_once('.').map_or((digits, None), |(w, f)| (w, Some(f)));
    let grouped = fieldcraft_engine::grouped(whole);
    match fraction {
        Some(f) => format!("{sign}{grouped}.{f}"),
        None => format!("{sign}{grouped}"),
    }
}

/// Whole numbers below this are written in full.
const IN_FULL_BELOW: f64 = 1e9; // unit-factors: a count of digits, not a unit

/// A number in a few significant figures: whole numbers below a billion in full, grouped by
/// [`fieldcraft_engine::grouped`] ("210,000"); others as [`number`].
pub fn quantity(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < IN_FULL_BELOW {
        let out = fieldcraft_engine::grouped(&format!("{}", v.abs() as u64));
        return if v < 0.0 { format!("−{out}") } else { out };
    }
    // Trailing zeros say nothing here: "0.3", "7.85e−9".
    let s = number(v);
    let (mantissa, exponent) = s.split_once('e').map_or((s.as_str(), None), |(m, e)| (m, Some(e)));
    let mantissa = if mantissa.contains('.') { mantissa.trim_end_matches('0').trim_end_matches('.') } else { mantissa };
    let out = exponent.map_or_else(|| mantissa.to_string(), |e| format!("{mantissa}e{e}"));
    out.replace('-', "−")
}

/// A field's value as short words, never JSON: numbers as [`quantity`], strings
/// as they are, lists as their items (a list of lists as its rows in parentheses; a list of
/// objects, or one nested too deep, as its count), objects as `key value` pairs; long text is
/// shortened.
pub fn value_text(v: &Value) -> String {
    const MAX: usize = 160;
    let s = words(v, 0);
    // An object's text starts with its first key: a sentence.
    let s = match v {
        Value::Object(_) => {
            let mut c = s.chars();
            c.next().map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
        }
        _ => s,
    };
    crate::elide::words(&s, MAX).into_owned()
}

/// Lists longer than this show their length and first items.
const LIST: usize = 12;
/// Nesting worded at most; a deeper list or object is given by its count.
const DEPTH: usize = 2;

fn words(v: &Value, depth: usize) -> String {
    let count = |n: usize, word: &str| if n == 1 { format!("1 {word}") } else { format!("{n} {word}s") };
    // A nested list or object is bracketed by parentheses, so its commas stay its own.
    let nested = |x: &Value| match x {
        Value::Array(a) if !a.is_empty() && depth + 1 < DEPTH && !a.iter().any(Value::is_object) => format!("({})", words(x, depth + 1)),
        Value::Object(o) if !o.is_empty() && depth + 1 < DEPTH => format!("({})", words(x, depth + 1)),
        _ => words(x, depth + 1),
    };
    match v {
        Value::Null => "—".into(),
        Value::Bool(b) => (if *b { "yes" } else { "no" }).into(),
        Value::Number(n) => n.as_f64().map_or_else(|| n.to_string(), quantity),
        Value::String(s) => s.clone(),
        Value::Array(a) if a.is_empty() => "none".into(),
        Value::Array(a) if depth >= DEPTH || a.iter().any(Value::is_object) => count(a.len(), "item"),
        Value::Array(a) => {
            let first: Vec<String> = a.iter().take(LIST).map(nested).collect();
            if a.len() > LIST { format!("{} items: {}, …", a.len(), first.join(", ")) } else { first.join(", ") }
        }
        Value::Object(o) if o.is_empty() => "none".into(),
        Value::Object(o) if depth >= DEPTH => count(o.len(), "field"),
        // Pairs are split by semicolons, so only an object value needs its parentheses.
        Value::Object(o) => o
            .iter()
            .map(|(k, x)| format!("{} {}", k.replace('_', " "), if x.is_object() { nested(x) } else { words(x, depth + 1) }))
            .collect::<Vec<_>>()
            .join("; "),
    }
}
