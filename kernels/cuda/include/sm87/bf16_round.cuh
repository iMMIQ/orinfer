// SM87 explicit round-to-nearest-even BF16 conversion helpers.
__device__ __forceinline__ float orinfer_round_bf16(float x) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return __uint_as_float(static_cast<unsigned>(h) << 16);
}
__device__ __forceinline__ void orinfer_store_bf16(void* p, float x) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    *static_cast<unsigned short*>(p) = h;
}
