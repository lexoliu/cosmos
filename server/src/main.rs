//! Entry point for the headless server. The server itself is
//! `cosmos_server::server`, so the library and the binary share one build of
//! it rather than compiling the same file twice.

fn main() {
    cosmos_server::server::run();
}
