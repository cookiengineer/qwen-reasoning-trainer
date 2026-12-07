// Q8_0 token-major K/V cache readers.
//
// The including shader must declare two readonly uint buffers named `kw` and
// `vw` holding the raw Q8_0 bytes, and a push constant block with `uint hd`.
// The cache layout is [token][nHeadKV][headDim/32 blocks], each block 34 bytes:
// a little-endian fp16 scale followed by 32 int8 values.
//
// The byte helpers are deliberately scalar: the indexed attention path is
// memory-bound on the selected rows, and the dense phase only runs for the
// first ~2k tokens.

uint q8ByteK(uint off) {
    uint w = kw[off >> 2u];
    return (w >> ((off & 3u) << 3u)) & 0xFFu;
}

uint q8ByteV(uint off) {
    uint w = vw[off >> 2u];
    return (w >> ((off & 3u) << 3u)) & 0xFFu;
}

float q8ScaleK(uint off) {
    uint h = q8ByteK(off) | (q8ByteK(off + 1u) << 8u);
    return unpackHalf2x16(h).x;
}

float q8ScaleV(uint off) {
    uint h = q8ByteV(off) | (q8ByteV(off + 1u) << 8u);
    return unpackHalf2x16(h).x;
}

int q8Int8K(uint off) {
    int v = int(q8ByteK(off));
    return v > 127 ? v - 256 : v;
}

int q8Int8V(uint off) {
    int v = int(q8ByteV(off));
    return v > 127 ? v - 256 : v;
}
