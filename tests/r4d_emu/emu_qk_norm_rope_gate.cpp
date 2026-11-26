/* tests/r4d_emu: VRAM audit track R (26.11.2026) -- r4d_qk_norm_rope_gate.hip (rope_table, rope_table_at_row) on the host SIMT
 * emulator. The unit names two ROCm bf16 conversions the emulator's hip_bf16.h does not define; here they are the emulator
 * type's own (round to nearest even from float, NaN kept quiet; widening exact), as ROCm's. */
#include <hip/hip_bf16.h>
inline float __bfloat162float(__hip_bfloat16 x) { return (float)x; }
inline __hip_bfloat16 __float2bfloat16(float f) { return __hip_bfloat16(f); }
#include "r4d_qk_norm_rope_gate.hip"
