//! FieldCraft's forms: a command's parameters drawn from its schema
//! ([`fieldcraft_engine::schema`]) and edited in place as the JSON the command takes.
//!
//! [`form::show`] draws one inside the `Ui` it is given and reports what changed. It knows no
//! window: the names a field can refer to, what is selected in the view and the units come in
//! through [`form::Context`], and every colour is the kit's theme in effect, so a form looks like
//! the program it is in.
#![forbid(unsafe_code)]

pub mod elide;
#[cfg(any(test, feature = "test-support"))]
pub mod examples;
pub mod fields;
pub mod form;
pub mod look;
pub mod picks;
mod pictures;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod words;
