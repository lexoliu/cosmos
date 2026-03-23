use std::borrow::Cow;

pub type GameStr = Cow<'static, str>;
pub type GameSlice<T> = Cow<'static, [T]>;

#[must_use]
pub const fn static_str(value: &'static str) -> GameStr {
    Cow::Borrowed(value)
}

#[must_use]
pub const fn static_slice<T>(value: &'static [T]) -> GameSlice<T>
where
    [T]: ToOwned,
{
    Cow::Borrowed(value)
}
