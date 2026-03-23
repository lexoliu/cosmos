pub fn leak_str(value: String) -> &'static str {
    Box::leak(value.into_boxed_str())
}

pub fn leak_slice<T>(values: Vec<T>) -> &'static [T] {
    Box::leak(values.into_boxed_slice())
}

pub fn leak_str_slice(values: Vec<String>) -> &'static [&'static str] {
    let leaked = values.into_iter().map(leak_str).collect();
    leak_slice(leaked)
}
