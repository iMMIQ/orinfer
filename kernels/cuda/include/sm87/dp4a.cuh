// SM87 DP4A integer dot-product helper.
__device__ __forceinline__ int orinfer_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}
