fn reserve_rays(counter: u32, count: u32) -> u32 {
    return atomicAdd(&ice_work.counts[counter], count);
}

fn release_rays(count: u32) {
    atomicSub(&ice_work.reserved_rays, count);
}
