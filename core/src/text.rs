use std::borrow::Cow;

/// Static-first copy-on-write string used across content definitions.
pub type GameStr = Cow<'static, str>;
/// Static-first copy-on-write slice used across content definitions.
pub type GameSlice<T> = Cow<'static, [T]>;

/// Wraps a `'static` string slice in a [`GameStr`].
#[must_use]
pub const fn static_str(value: &'static str) -> GameStr {
    Cow::Borrowed(value)
}

/// Wraps a `'static` slice in a [`GameSlice`].
#[must_use]
pub const fn static_slice<T>(value: &'static [T]) -> GameSlice<T>
where
    [T]: ToOwned,
{
    Cow::Borrowed(value)
}
