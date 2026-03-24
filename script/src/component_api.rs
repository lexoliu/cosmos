use anyhow::{Context, anyhow};
use wit_component::{ComponentEncoder, StringEncoding, embed_component_metadata};
use wit_parser::{Resolve, WorldId};

const PROCESSOR_WORLD_NAME: &str = "processor";
const PROCESSOR_WIT_PATH: &str = "processor.wit";
const PROCESSOR_WIT_SOURCE: &str = include_str!("../wit/processor.wit");

pub fn compile_wasm_component(source: &str) -> anyhow::Result<Vec<u8>> {
    let mut core_module = wat::parse_str(source)
        .map_err(|error| anyhow!("compile wasm text module: {error}"))?;
    let (resolve, world) = processor_world()?;
    embed_component_metadata(&mut core_module, &resolve, world, StringEncoding::UTF8)
        .context("embed processor WIT metadata into core wasm")?;
    ComponentEncoder::default()
        .module(&core_module)
        .context("load WIT-annotated core wasm for component encoding")?
        .validate(true)
        .encode()
        .context("encode processor component")
}

pub fn processor_world() -> anyhow::Result<(Resolve, WorldId)> {
    let mut resolve = Resolve::default();
    let package = resolve
        .push_str(PROCESSOR_WIT_PATH, PROCESSOR_WIT_SOURCE)
        .context("parse processor WIT package")?;
    let world = resolve
        .select_world(&[package], Some(PROCESSOR_WORLD_NAME))
        .context("select processor WIT world")?;
    Ok((resolve, world))
}
