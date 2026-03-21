@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) _gid: vec3<u32>) {
}
