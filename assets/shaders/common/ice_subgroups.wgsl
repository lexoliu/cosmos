// Each active invocation claims at least one slot. The first active
// lane reserves their combined range and broadcasts its start.
fn reserve_rays(counter: u32, count: u32) -> u32 {
    let offset = subgroupExclusiveAdd(count);
    let total = subgroupAdd(count);
    var base = 0u;
    if (offset == 0u) {
        base = atomicAdd(&ice_work.counts[counter], total);
    }
    return subgroupBroadcastFirst(base) + offset;
}

fn release_rays(count: u32) {
    let total = subgroupAdd(count);
    if (subgroupExclusiveAdd(count) == 0u) {
        atomicSub(&ice_work.reserved_rays, total);
    }
}
