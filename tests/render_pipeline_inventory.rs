use cosmos_render::{ALL_COMPUTE_PIPELINES, PHASE_FIVE_PIPELINES, PHASE_ONE_PIPELINES};

#[test]
fn compute_pipeline_inventory_is_stable() {
    assert!(PHASE_ONE_PIPELINES.len() >= 2);
    assert!(PHASE_FIVE_PIPELINES.len() >= 10);
    assert!(ALL_COMPUTE_PIPELINES.len() >= PHASE_ONE_PIPELINES.len() + PHASE_FIVE_PIPELINES.len());
}
