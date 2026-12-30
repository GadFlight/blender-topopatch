// SPDX-License-Identifier: CC0-1.0
#[test]
fn parallel_and_chunked_updates_match_one_serial_hash() {
    let data: Vec<u8> = (0..3_000_000u32)
        .map(|i| i.wrapping_mul(2_654_435_761) as u8)
        .collect();
    let mut parallel = blake3::Hasher::new();
    _analysis::digest::feed(&mut parallel, &data);
    let mut chunked = blake3::Hasher::new();
    for part in data.chunks(1000) {
        _analysis::digest::feed(&mut chunked, part);
    }
    let expected = blake3::hash(&data);
    assert_eq!(parallel.finalize(), expected);
    assert_eq!(chunked.finalize(), expected);
}
