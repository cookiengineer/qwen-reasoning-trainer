// Grouped quantized expert transposed GEMM body:
//   dX[k,p] = sum_n dequant(W[e_p,n,k]) * dY[n,p].
//
// W is a quantized parent [K,N,E] in GGML layout. Expert e occupies rows
// [e*N, (e+1)*N); the decoder is reused by shifting the row index with
// QDECODE(e*N + n, k). dY is [N,P], shared across experts because every pair
// has the same N output features. starts/counts delimit each expert's
// contiguous pair range so a column tile never spans two experts.
//
// Each output element is written by exactly one expert tile, so no atomics are
// needed. The including shader supplies #version, defines QDECODE(n, kk), and
// includes this file.

layout(local_size_x = 8, local_size_y = 16) in;

layout(binding = 0) readonly buffer W      { uint  data[];   };
layout(binding = 1) readonly buffer D      { float d[];      };
layout(binding = 2) readonly buffer Starts { float starts[]; };
layout(binding = 3) readonly buffer Counts { float counts[]; };
layout(binding = 4)         buffer O      { float o[];      };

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
#define TKMICRO 4
#define TNMICRO 4

shared float Ws[TK][TM + 4];
shared float Ds[TK][TN + 4];

void main() {
    uint tx = gl_LocalInvocationID.x; // 0..7
    uint ty = gl_LocalInvocationID.y; // 0..15
    uint tid = ty * 8u + tx;
    uint k0 = gl_WorkGroupID.x * TM;
    uint tile = gl_WorkGroupID.y;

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

    float acc[TKMICRO][TNMICRO];
    for (uint i = 0u; i < TKMICRO; i++) {
        for (uint j = 0u; j < TNMICRO; j++) {
            acc[i][j] = 0.0;
        }
    }

    for (uint r0 = 0u; r0 < p.N; r0 += TK) {
        // W tile: Ws[r][k] = dequant(W[expert, r0+r, k0+k])
        for (uint idx = tid; idx < TK * TM; idx += 128u) {
            uint r = idx / TM;
            uint k = idx - r * TM;
            uint rr = r0 + r;
            uint kk = k0 + k;
            Ws[r][k] = (rr < p.N && kk < p.K) ? QDECODE(rowBase + rr, kk) : 0.0;
        }
        // D tile: Ds[r][m] = dY[(r0+r), pairStart+m]
        for (uint idx = tid; idx < TN * TK; idx += 128u) {
            uint m = idx / TK;
            uint r = idx - m * TK;
            uint rr = r0 + r;
            Ds[r][m] = (rr < p.N && m < pairCols) ? d[rr + (pairStart + m) * p.N] : 0.0;
        }
        barrier();

        if (tx * TNMICRO < pairCols) {
            for (uint r = 0u; r < TK; r++) {
                float wv[TKMICRO];
                float dv[TNMICRO];
                for (uint i = 0u; i < TKMICRO; i++) {
                    wv[i] = Ws[r][ty * TKMICRO + i];
                }
                for (uint j = 0u; j < TNMICRO; j++) {
                    dv[j] = Ds[r][tx * TNMICRO + j];
                }
                for (uint i = 0u; i < TKMICRO; i++) {
                    for (uint j = 0u; j < TNMICRO; j++) {
                        acc[i][j] += wv[i] * dv[j];
                    }
                }
            }
        }
        barrier();
    }

    for (uint i = 0u; i < TKMICRO; i++) {
        uint k = k0 + ty * TKMICRO + i;
        if (k >= p.K) {
            continue;
        }
        for (uint j = 0u; j < TNMICRO; j++) {
            uint col = tx * TNMICRO + j;
            if (col >= pairCols) {
                continue;
            }
            o[(pairStart + col) * p.K + k] = acc[i][j];
        }
    }
}
