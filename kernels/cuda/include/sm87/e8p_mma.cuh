// Parity toggles every nibble's low bit and the first coordinate's sign.
// Fold both into one final XOR; PRMT then uses a constant source and does
// not depend on the population count. Selector nibbles contain only 0..3.
__device__ __forceinline__ unsigned nib_fast(unsigned c,unsigned b){unsigned pp=__popc(c&255u)&1u;unsigned sel=(c&0x33u)|((c&0xccu)<<6),r;asm("prmt.b32 %0, %1, 0, %2;":"=r"(r):"r"(0xeee00e00u),"r"(sel));return b^r^(pp*0x1111111fu);}

__device__ __forceinline__ unsigned nib_pair(const unsigned short* p){return *reinterpret_cast<const unsigned*>(p);}
__device__ __forceinline__ void nib_store2(signed char* p,unsigned a,unsigned b){*reinterpret_cast<uint2*>(p)=make_uint2(a,b);}

__device__ __forceinline__ void nib_mma_low(int* d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
 asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void nib_mma_high(int* d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
 asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void nib_ldm4(const signed char* p,unsigned* out) {unsigned a=__cvta_generic_to_shared(p);asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(out[0]),"=r"(out[1]),"=r"(out[2]),"=r"(out[3]) : "r"(a));}
__device__ __forceinline__ void nib_ldm2(const signed char* p,unsigned* out) {unsigned a=__cvta_generic_to_shared(p);asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(out[0]),"=r"(out[1]) : "r"(a));}
__device__ __forceinline__ void nib_store(signed char* p,unsigned x){*reinterpret_cast<unsigned*>(p)=x;}
__device__ __forceinline__ int nib_sum(unsigned a,unsigned b){return __dp4a((int)a,0x01010101,__dp4a((int)b,0x01010101,0));}
__device__ __forceinline__ unsigned nib_low_plane(unsigned x,unsigned y){unsigned t0,t1,r;asm("prmt.b32 %0, %1, %2, 0x5410;":"=r"(t0):"r"(x),"r"(y));asm("prmt.b32 %0, %1, %2, 0x7632;":"=r"(t1):"r"(x),"r"(y));asm("lop3.b32 %0, %1, %2, %3, 0xe4;":"=r"(r):"r"(t0),"r"(t1<<4),"r"(0x0f0f0f0fu));return r;}
__device__ __forceinline__ unsigned nib_high_plane(unsigned x,unsigned y){unsigned t0,t1,r;asm("prmt.b32 %0, %1, %2, 0x5410;":"=r"(t0):"r"(x),"r"(y));asm("prmt.b32 %0, %1, %2, 0x7632;":"=r"(t1):"r"(x),"r"(y));asm("lop3.b32 %0, %1, %2, %3, 0xe4;":"=r"(r):"r"(t0>>4),"r"(t1),"r"(0x0f0f0f0fu));return r;}

// Produce one K64 partial at a time. The caller folds it into the final
// INT32 accumulator before reusing these four output registers.
__device__ __forceinline__ void e8p_fold_low(int* d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
 asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(0));
}
__device__ __forceinline__ void e8p_fold_high(int* d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
 asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(0));
}
