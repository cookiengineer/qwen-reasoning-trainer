// Grouped quantized expert GEMM body: C[n,p] = sum_k dequant(W[e_p,n,k]) * x[k,p].
//
// W is a quantized parent [K,N,E] in GGML layout. Expert e occupies rows
// [e*N, (e+1)*N), each row K elements long; the decoder is reused unchanged by
// shifting the row index with QDECODE(e*N + n, k). X is the compact activation
// [K,P] whose columns are the flattened (token, expert) pairs. starts/counts
// hold each expert's contiguous pair range, so a workgroup's column tile never
// spans two experts.
//
// The including shader supplies #version, defines QDECODE(n, kk), and includes
// this file. tileCols (4..32) is the number of pair columns per workgroup;
// totalTiles is encoded in the y dispatch dimension.

layout(local_size_x = 8, local_size_y = 16) in;

layout(binding = 0) readonly  buffer W      { uint  data[];   };
layout(binding = 1) readonly  buffer X      { float x[];      };
layout(binding = 2) readonly  buffer Starts { float starts[]; };
layout(binding = 3) readonly  buffer Counts { float counts[]; };
layout(binding = 4) writeonly buffer C      { float c[];      };

layout(push_constant) uniform P {
    uint K;
    uint N;
    uint P;
    uint E;
    uint tileCols;
    uint pad;
} p;

#include "quant_decode.glsl"

#define TM 64
#define TN 32
#define TK 16
#define TMICRO 4
#define TNMICRO 4

shared float As[TK][TM + 4];
shared float Bs[TK][TN + 4];

void main() {
    uint tx = gl_LocalInvocationID.x; // 0..7
    uint ty = gl_LocalInvocationID.y; // 0..15
    uint tid = ty * 8u + tx;
    uint n0 = gl_WorkGroupID.x * TM;
    uint tile = gl_WorkGroupID.y;

    // Map the flattened tile index to (expert, tile within expert).
    uint expert = 0u;
    uint cum = 0u;
    uint tileInExpert = 0u;
    uint pairStart = 0u;
    uint pairCols = 0u;
    for (uint ee = 0u; ee < p.E; ee++) {
        uint cnt = uint(counts[ee]);
        if (cnt == 0u) {
            continue;
        }
        uint nt = (cnt + p.tileCols - 1u) / p.tileCols;
        if (tile < cum + nt) {
            expert = ee;
            tileInExpert = tile - cum;
            pairStart = uint(starts[ee]) + tileInExpert * p.tileCols;
            pairCols = min(p.tileCols, cnt - tileInExpert * p.tileCols);
            break;
        }
        cum += nt;
    }
    if (pairCols == 0u) {
        return;
    }
    uint rowBase = expert * p.N;

    float acc[TMICRO][TNMICRO];
    for (uint i = 0u; i < TMICRO; i++) {
        for (uint j = 0u; j < TNMICRO; j++) {
            acc[i][j] = 0.0;
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += TK) {
        // A tile: As[k][r] = dequant(W[expert, n0+r, k0+k])
        for (uint idx = tid; idx < TM * TK; idx += 128u) {
            uint r = idx / TK;
            uint k = idx - r * TK;
            uint n = n0 + r;
            uint kk = k0 + k;
            As[k][r] = (n < p.N && kk < p.K) ? QDECODE(rowBase + n, kk) : 0.0;
        }
        // B tile: Bs[k][m] = x[(pairStart + m), k0+k]
        for (uint idx = tid; idx < TN * TK; idx += 128u) {
            uint m = idx / TK;
            uint k = idx - m * TK;
            uint kk = k0 + k;
            Bs[k][m] = (m < pairCols && kk < p.K) ? x[(pairStart + m) * p.K + kk] : 0.0;
        }
        barrier();

        if (tx * TNMICRO < pairCols) {
            for (uint k = 0u; k < TK; k++) {
                float av[TMICRO];
                float bv[TNMICRO];
                for (uint i = 0u; i < TMICRO; i++) {
                    av[i] = As[k][ty * TMICRO + i];
                }
                for (uint j = 0u; j < TNMICRO; j++) {
                    bv[j] = Bs[k][tx * TNMICRO + j];
                }
                for (uint i = 0u; i < TMICRO; i++) {
                    for (uint j = 0u; j < TNMICRO; j++) {
                        acc[i][j] += av[i] * bv[j];
                    }
                }
            }
        }
        barrier();
    }

    for (uint i = 0u; i < TMICRO; i++) {
        uint n = n0 + ty * TMICRO + i;
        if (n >= p.N || ty * TMICRO + i >= TM) {
            continue;
        }
        for (uint j = 0u; j < TNMICRO; j++) {
            uint col = tx * TNMICRO + j;
            if (col >= pairCols) {
                continue;
            }
            c[(pairStart + col) * p.N + n] = acc[i][j];
        }
    }
}
