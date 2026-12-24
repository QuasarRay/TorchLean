// The pointwise kernels of the LibTorch buffer operations, written by
// scripts/generate/pointwise.lean from TorchLean.LibTorch.Pointwise.header; do not edit.
#pragma once

namespace torchlean::pointwise {

// A formula: its name, its tensor and constant inputs, and its kernels over one
// output and, for one that an operation over an array of buffers launches, over a
// table of parts, each in binary32 (index 0) and binary64 (index 1). `sixteen` is
// whether binary16 and bfloat16 buffers run the binary32 kernels, each operation
// rounded to the format.
struct Formula {
  const char* name;
  unsigned tensors;
  unsigned constants;
  bool sixteen;
  const char* single[2];
  const char* parts[2];
};

// Buffer.meanUpdate: mean and sample; 1 - w and w.
inline constexpr Formula mean_update = {
    "mean_update", 2, 2, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
unsigned long long u4 = 0ULL;
float v5 = input3[u4];
float v6 = __uint_as_float(1065353216U);
float v7 = __fmul_rn(v1, v5);
float v8 = __fmul_rn(v0, v3);
float v9 = __fmaf_rn(v6, v7, v8);
float v10 = __uint_as_float(1065353216U);
float v11 = __uint_as_float(3212836864U);
float v12 = __fmaf_rn(v11, v0, v1);
float v13 = __fmul_rn(v12, v5);
float v14 = __fmaf_rn(v10, v0, v13);
bool p15 = (!isnan(v0) && signbit(v0));
float v16;
if (p15) {
bool p17 = (!isnan(v1) && signbit(v1));
float v18;
if (p17) {
v18 = v14;
} else {
v18 = v9;
}
v16 = v18;
} else {
bool p19 = (!isnan(v1) && signbit(v1));
float v20;
if (p19) {
v20 = v9;
} else {
v20 = v14;
}
v16 = v20;
}
bool p21 = isnan(v0);
float v22;
if (p21) {
v22 = v0;
} else {
bool p23 = isnan(v1);
float v24;
if (p23) {
v24 = v1;
} else {
bool p25 = (v0 < v1);
float v26;
if (p25) {
v26 = v0;
} else {
bool p27 = (v1 < v0);
float v28;
if (p27) {
v28 = v1;
} else {
bool p29 = (!isnan(v0) && signbit(v0));
float v30;
if (p29) {
v30 = v0;
} else {
v30 = v1;
}
v28 = v30;
}
v26 = v28;
}
v24 = v26;
}
v22 = v24;
}
bool p31 = isnan(v16);
float v32;
if (p31) {
v32 = v16;
} else {
bool p33 = isnan(v22);
float v34;
if (p33) {
v34 = v22;
} else {
bool p35 = (v16 < v22);
float v36;
if (p35) {
v36 = v22;
} else {
bool p37 = (v22 < v16);
float v38;
if (p37) {
v38 = v16;
} else {
bool p39 = (!isnan(v16) && signbit(v16));
float v40;
if (p39) {
v40 = v22;
} else {
v40 = v16;
}
v38 = v40;
}
v36 = v38;
}
v34 = v36;
}
v32 = v34;
}
bool p41 = isnan(v0);
float v42;
if (p41) {
v42 = v0;
} else {
bool p43 = isnan(v1);
float v44;
if (p43) {
v44 = v1;
} else {
bool p45 = (v0 < v1);
float v46;
if (p45) {
v46 = v1;
} else {
bool p47 = (v1 < v0);
float v48;
if (p47) {
v48 = v0;
} else {
bool p49 = (!isnan(v0) && signbit(v0));
float v50;
if (p49) {
v50 = v1;
} else {
v50 = v0;
}
v48 = v50;
}
v46 = v48;
}
v44 = v46;
}
v42 = v44;
}
bool p51 = isnan(v32);
float v52;
if (p51) {
v52 = v32;
} else {
bool p53 = isnan(v42);
float v54;
if (p53) {
v54 = v42;
} else {
bool p55 = (v32 < v42);
float v56;
if (p55) {
v56 = v32;
} else {
bool p57 = (v42 < v32);
float v58;
if (p57) {
v58 = v42;
} else {
bool p59 = (!isnan(v32) && signbit(v32));
float v60;
if (p59) {
v60 = v32;
} else {
v60 = v42;
}
v58 = v60;
}
v56 = v58;
}
v54 = v56;
}
v52 = v54;
}
float v61 = __uint_as_float(4286578688U);
bool p62 = (v61 < v22);
float v63;
if (p62) {
float v64 = __uint_as_float(2139095040U);
bool p65 = (v42 < v64);
float v66;
if (p65) {
v66 = v52;
} else {
v66 = v9;
}
v63 = v66;
} else {
v63 = v9;
}
output[index] = v63;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
unsigned long long u4 = 0ULL;
double v5 = input3[u4];
double v6 = __longlong_as_double((long long)4607182418800017408ULL);
double v7 = __dmul_rn(v1, v5);
double v8 = __dmul_rn(v0, v3);
double v9 = __fma_rn(v6, v7, v8);
double v10 = __longlong_as_double((long long)4607182418800017408ULL);
double v11 = __longlong_as_double((long long)13830554455654793216ULL);
double v12 = __fma_rn(v11, v0, v1);
double v13 = __dmul_rn(v12, v5);
double v14 = __fma_rn(v10, v0, v13);
bool p15 = (!isnan(v0) && signbit(v0));
double v16;
if (p15) {
bool p17 = (!isnan(v1) && signbit(v1));
double v18;
if (p17) {
v18 = v14;
} else {
v18 = v9;
}
v16 = v18;
} else {
bool p19 = (!isnan(v1) && signbit(v1));
double v20;
if (p19) {
v20 = v9;
} else {
v20 = v14;
}
v16 = v20;
}
bool p21 = isnan(v0);
double v22;
if (p21) {
v22 = v0;
} else {
bool p23 = isnan(v1);
double v24;
if (p23) {
v24 = v1;
} else {
bool p25 = (v0 < v1);
double v26;
if (p25) {
v26 = v0;
} else {
bool p27 = (v1 < v0);
double v28;
if (p27) {
v28 = v1;
} else {
bool p29 = (!isnan(v0) && signbit(v0));
double v30;
if (p29) {
v30 = v0;
} else {
v30 = v1;
}
v28 = v30;
}
v26 = v28;
}
v24 = v26;
}
v22 = v24;
}
bool p31 = isnan(v16);
double v32;
if (p31) {
v32 = v16;
} else {
bool p33 = isnan(v22);
double v34;
if (p33) {
v34 = v22;
} else {
bool p35 = (v16 < v22);
double v36;
if (p35) {
v36 = v22;
} else {
bool p37 = (v22 < v16);
double v38;
if (p37) {
v38 = v16;
} else {
bool p39 = (!isnan(v16) && signbit(v16));
double v40;
if (p39) {
v40 = v22;
} else {
v40 = v16;
}
v38 = v40;
}
v36 = v38;
}
v34 = v36;
}
v32 = v34;
}
bool p41 = isnan(v0);
double v42;
if (p41) {
v42 = v0;
} else {
bool p43 = isnan(v1);
double v44;
if (p43) {
v44 = v1;
} else {
bool p45 = (v0 < v1);
double v46;
if (p45) {
v46 = v1;
} else {
bool p47 = (v1 < v0);
double v48;
if (p47) {
v48 = v0;
} else {
bool p49 = (!isnan(v0) && signbit(v0));
double v50;
if (p49) {
v50 = v1;
} else {
v50 = v0;
}
v48 = v50;
}
v46 = v48;
}
v44 = v46;
}
v42 = v44;
}
bool p51 = isnan(v32);
double v52;
if (p51) {
v52 = v32;
} else {
bool p53 = isnan(v42);
double v54;
if (p53) {
v54 = v42;
} else {
bool p55 = (v32 < v42);
double v56;
if (p55) {
v56 = v32;
} else {
bool p57 = (v42 < v32);
double v58;
if (p57) {
v58 = v42;
} else {
bool p59 = (!isnan(v32) && signbit(v32));
double v60;
if (p59) {
v60 = v32;
} else {
v60 = v42;
}
v58 = v60;
}
v56 = v58;
}
v54 = v56;
}
v52 = v54;
}
double v61 = __longlong_as_double((long long)18442240474082181120ULL);
bool p62 = (v61 < v22);
double v63;
if (p62) {
double v64 = __longlong_as_double((long long)9218868437227405312ULL);
bool p65 = (v42 < v64);
double v66;
if (p65) {
v66 = v52;
} else {
v66 = v9;
}
v63 = v66;
} else {
v63 = v9;
}
output[index] = v63;
}
)CUDA"},
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 5ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 5ULL;
unsigned long long index = global - part[0];
float* output = (float*)part[2];
if (index >= part[1]) {
output[index] = __uint_as_float(0U);
return;
}
const float* input0 = (const float*)part[3];
const float* input1 = (const float*)part[4];
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
unsigned long long u4 = 0ULL;
float v5 = input3[u4];
float v6 = __uint_as_float(1065353216U);
float v7 = __fmul_rn(v1, v5);
float v8 = __fmul_rn(v0, v3);
float v9 = __fmaf_rn(v6, v7, v8);
float v10 = __uint_as_float(1065353216U);
float v11 = __uint_as_float(3212836864U);
float v12 = __fmaf_rn(v11, v0, v1);
float v13 = __fmul_rn(v12, v5);
float v14 = __fmaf_rn(v10, v0, v13);
bool p15 = (!isnan(v0) && signbit(v0));
float v16;
if (p15) {
bool p17 = (!isnan(v1) && signbit(v1));
float v18;
if (p17) {
v18 = v14;
} else {
v18 = v9;
}
v16 = v18;
} else {
bool p19 = (!isnan(v1) && signbit(v1));
float v20;
if (p19) {
v20 = v9;
} else {
v20 = v14;
}
v16 = v20;
}
bool p21 = isnan(v0);
float v22;
if (p21) {
v22 = v0;
} else {
bool p23 = isnan(v1);
float v24;
if (p23) {
v24 = v1;
} else {
bool p25 = (v0 < v1);
float v26;
if (p25) {
v26 = v0;
} else {
bool p27 = (v1 < v0);
float v28;
if (p27) {
v28 = v1;
} else {
bool p29 = (!isnan(v0) && signbit(v0));
float v30;
if (p29) {
v30 = v0;
} else {
v30 = v1;
}
v28 = v30;
}
v26 = v28;
}
v24 = v26;
}
v22 = v24;
}
bool p31 = isnan(v16);
float v32;
if (p31) {
v32 = v16;
} else {
bool p33 = isnan(v22);
float v34;
if (p33) {
v34 = v22;
} else {
bool p35 = (v16 < v22);
float v36;
if (p35) {
v36 = v22;
} else {
bool p37 = (v22 < v16);
float v38;
if (p37) {
v38 = v16;
} else {
bool p39 = (!isnan(v16) && signbit(v16));
float v40;
if (p39) {
v40 = v22;
} else {
v40 = v16;
}
v38 = v40;
}
v36 = v38;
}
v34 = v36;
}
v32 = v34;
}
bool p41 = isnan(v0);
float v42;
if (p41) {
v42 = v0;
} else {
bool p43 = isnan(v1);
float v44;
if (p43) {
v44 = v1;
} else {
bool p45 = (v0 < v1);
float v46;
if (p45) {
v46 = v1;
} else {
bool p47 = (v1 < v0);
float v48;
if (p47) {
v48 = v0;
} else {
bool p49 = (!isnan(v0) && signbit(v0));
float v50;
if (p49) {
v50 = v1;
} else {
v50 = v0;
}
v48 = v50;
}
v46 = v48;
}
v44 = v46;
}
v42 = v44;
}
bool p51 = isnan(v32);
float v52;
if (p51) {
v52 = v32;
} else {
bool p53 = isnan(v42);
float v54;
if (p53) {
v54 = v42;
} else {
bool p55 = (v32 < v42);
float v56;
if (p55) {
v56 = v32;
} else {
bool p57 = (v42 < v32);
float v58;
if (p57) {
v58 = v42;
} else {
bool p59 = (!isnan(v32) && signbit(v32));
float v60;
if (p59) {
v60 = v32;
} else {
v60 = v42;
}
v58 = v60;
}
v56 = v58;
}
v54 = v56;
}
v52 = v54;
}
float v61 = __uint_as_float(4286578688U);
bool p62 = (v61 < v22);
float v63;
if (p62) {
float v64 = __uint_as_float(2139095040U);
bool p65 = (v42 < v64);
float v66;
if (p65) {
v66 = v52;
} else {
v66 = v9;
}
v63 = v66;
} else {
v63 = v9;
}
output[index] = v63;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 5ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 5ULL;
unsigned long long index = global - part[0];
double* output = (double*)part[2];
if (index >= part[1]) {
output[index] = __longlong_as_double((long long)0ULL);
return;
}
const double* input0 = (const double*)part[3];
const double* input1 = (const double*)part[4];
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
unsigned long long u4 = 0ULL;
double v5 = input3[u4];
double v6 = __longlong_as_double((long long)4607182418800017408ULL);
double v7 = __dmul_rn(v1, v5);
double v8 = __dmul_rn(v0, v3);
double v9 = __fma_rn(v6, v7, v8);
double v10 = __longlong_as_double((long long)4607182418800017408ULL);
double v11 = __longlong_as_double((long long)13830554455654793216ULL);
double v12 = __fma_rn(v11, v0, v1);
double v13 = __dmul_rn(v12, v5);
double v14 = __fma_rn(v10, v0, v13);
bool p15 = (!isnan(v0) && signbit(v0));
double v16;
if (p15) {
bool p17 = (!isnan(v1) && signbit(v1));
double v18;
if (p17) {
v18 = v14;
} else {
v18 = v9;
}
v16 = v18;
} else {
bool p19 = (!isnan(v1) && signbit(v1));
double v20;
if (p19) {
v20 = v9;
} else {
v20 = v14;
}
v16 = v20;
}
bool p21 = isnan(v0);
double v22;
if (p21) {
v22 = v0;
} else {
bool p23 = isnan(v1);
double v24;
if (p23) {
v24 = v1;
} else {
bool p25 = (v0 < v1);
double v26;
if (p25) {
v26 = v0;
} else {
bool p27 = (v1 < v0);
double v28;
if (p27) {
v28 = v1;
} else {
bool p29 = (!isnan(v0) && signbit(v0));
double v30;
if (p29) {
v30 = v0;
} else {
v30 = v1;
}
v28 = v30;
}
v26 = v28;
}
v24 = v26;
}
v22 = v24;
}
bool p31 = isnan(v16);
double v32;
if (p31) {
v32 = v16;
} else {
bool p33 = isnan(v22);
double v34;
if (p33) {
v34 = v22;
} else {
bool p35 = (v16 < v22);
double v36;
if (p35) {
v36 = v22;
} else {
bool p37 = (v22 < v16);
double v38;
if (p37) {
v38 = v16;
} else {
bool p39 = (!isnan(v16) && signbit(v16));
double v40;
if (p39) {
v40 = v22;
} else {
v40 = v16;
}
v38 = v40;
}
v36 = v38;
}
v34 = v36;
}
v32 = v34;
}
bool p41 = isnan(v0);
double v42;
if (p41) {
v42 = v0;
} else {
bool p43 = isnan(v1);
double v44;
if (p43) {
v44 = v1;
} else {
bool p45 = (v0 < v1);
double v46;
if (p45) {
v46 = v1;
} else {
bool p47 = (v1 < v0);
double v48;
if (p47) {
v48 = v0;
} else {
bool p49 = (!isnan(v0) && signbit(v0));
double v50;
if (p49) {
v50 = v1;
} else {
v50 = v0;
}
v48 = v50;
}
v46 = v48;
}
v44 = v46;
}
v42 = v44;
}
bool p51 = isnan(v32);
double v52;
if (p51) {
v52 = v32;
} else {
bool p53 = isnan(v42);
double v54;
if (p53) {
v54 = v42;
} else {
bool p55 = (v32 < v42);
double v56;
if (p55) {
v56 = v32;
} else {
bool p57 = (v42 < v32);
double v58;
if (p57) {
v58 = v42;
} else {
bool p59 = (!isnan(v32) && signbit(v32));
double v60;
if (p59) {
v60 = v32;
} else {
v60 = v42;
}
v58 = v60;
}
v56 = v58;
}
v54 = v56;
}
v52 = v54;
}
double v61 = __longlong_as_double((long long)18442240474082181120ULL);
bool p62 = (v61 < v22);
double v63;
if (p62) {
double v64 = __longlong_as_double((long long)9218868437227405312ULL);
bool p65 = (v42 < v64);
double v66;
if (p65) {
v66 = v52;
} else {
v66 = v9;
}
v63 = v66;
} else {
v63 = v9;
}
output[index] = v63;
}
)CUDA"}};

// the first moment of Buffer.adamStep: g and m; beta1 and 1 - beta1.
inline constexpr Formula adam_first_moment = {
    "adam_first_moment", 2, 2, false,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input3[u2];
unsigned long long u4 = 0ULL;
float v5 = input2[u4];
float v6 = __fmul_rn(v1, v5);
float v7 = __fmaf_rn(v0, v3, v6);
output[index] = v7;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input3[u2];
unsigned long long u4 = 0ULL;
double v5 = input2[u4];
double v6 = __dmul_rn(v1, v5);
double v7 = __fma_rn(v0, v3, v6);
output[index] = v7;
}
)CUDA"},
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 5ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 5ULL;
unsigned long long index = global - part[0];
float* output = (float*)part[2];
if (index >= part[1]) {
output[index] = __uint_as_float(0U);
return;
}
const float* input0 = (const float*)part[3];
const float* input1 = (const float*)part[4];
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input3[u2];
unsigned long long u4 = 0ULL;
float v5 = input2[u4];
float v6 = __fmul_rn(v1, v5);
float v7 = __fmaf_rn(v0, v3, v6);
output[index] = v7;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 5ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 5ULL;
unsigned long long index = global - part[0];
double* output = (double*)part[2];
if (index >= part[1]) {
output[index] = __longlong_as_double((long long)0ULL);
return;
}
const double* input0 = (const double*)part[3];
const double* input1 = (const double*)part[4];
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input3[u2];
unsigned long long u4 = 0ULL;
double v5 = input2[u4];
double v6 = __dmul_rn(v1, v5);
double v7 = __fma_rn(v0, v3, v6);
output[index] = v7;
}
)CUDA"}};

// the second moment of Buffer.adamStep: g and v; beta2 and 1 - beta2.
inline constexpr Formula adam_second_moment = {
    "adam_second_moment", 2, 2, false,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
float v4 = __fmul_rn(v1, v3);
unsigned long long u5 = 0ULL;
float v6 = input3[u5];
float v7 = __fmul_rn(v0, v0);
float v8 = __uint_as_float(2139095040U);
bool p9 = (v7 < v8);
float v10;
if (p9) {
float v11 = __fmaf_rn(v7, v6, v4);
v10 = v11;
} else {
float v12 = __uint_as_float(1065353216U);
float v13 = __fmul_rn(v0, v6);
float v14 = __fmul_rn(v13, v0);
float v15 = __fmaf_rn(v12, v14, v4);
v10 = v15;
}
output[index] = v10;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
double v4 = __dmul_rn(v1, v3);
unsigned long long u5 = 0ULL;
double v6 = input3[u5];
double v7 = __dmul_rn(v0, v0);
double v8 = __longlong_as_double((long long)9218868437227405312ULL);
bool p9 = (v7 < v8);
double v10;
if (p9) {
double v11 = __fma_rn(v7, v6, v4);
v10 = v11;
} else {
double v12 = __longlong_as_double((long long)4607182418800017408ULL);
double v13 = __dmul_rn(v0, v6);
double v14 = __dmul_rn(v13, v0);
double v15 = __fma_rn(v12, v14, v4);
v10 = v15;
}
output[index] = v10;
}
)CUDA"},
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 5ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 5ULL;
unsigned long long index = global - part[0];
float* output = (float*)part[2];
if (index >= part[1]) {
output[index] = __uint_as_float(0U);
return;
}
const float* input0 = (const float*)part[3];
const float* input1 = (const float*)part[4];
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
float v4 = __fmul_rn(v1, v3);
unsigned long long u5 = 0ULL;
float v6 = input3[u5];
float v7 = __fmul_rn(v0, v0);
float v8 = __uint_as_float(2139095040U);
bool p9 = (v7 < v8);
float v10;
if (p9) {
float v11 = __fmaf_rn(v7, v6, v4);
v10 = v11;
} else {
float v12 = __uint_as_float(1065353216U);
float v13 = __fmul_rn(v0, v6);
float v14 = __fmul_rn(v13, v0);
float v15 = __fmaf_rn(v12, v14, v4);
v10 = v15;
}
output[index] = v10;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 5ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 5ULL;
unsigned long long index = global - part[0];
double* output = (double*)part[2];
if (index >= part[1]) {
output[index] = __longlong_as_double((long long)0ULL);
return;
}
const double* input0 = (const double*)part[3];
const double* input1 = (const double*)part[4];
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
double v4 = __dmul_rn(v1, v3);
unsigned long long u5 = 0ULL;
double v6 = input3[u5];
double v7 = __dmul_rn(v0, v0);
double v8 = __longlong_as_double((long long)9218868437227405312ULL);
bool p9 = (v7 < v8);
double v10;
if (p9) {
double v11 = __fma_rn(v7, v6, v4);
v10 = v11;
} else {
double v12 = __longlong_as_double((long long)4607182418800017408ULL);
double v13 = __dmul_rn(v0, v6);
double v14 = __dmul_rn(v13, v0);
double v15 = __fma_rn(v12, v14, v4);
v10 = v15;
}
output[index] = v10;
}
)CUDA"}};

// the parameter of Buffer.adamStep: p and the new m and v; 1 / d1, d1, 1 / d2, d2, epsilon, whether it decays, the decay and the scale.
inline constexpr Formula adam_parameter = {
    "adam_parameter", 3, 8, false,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, const float* input2, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1, unsigned long long word2, unsigned long long word3, unsigned long long word4, unsigned long long word5, unsigned long long word6, unsigned long long word7) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input3[1] = {__uint_as_float((unsigned int)word0)};
const float input4[1] = {__uint_as_float((unsigned int)word1)};
const float input5[1] = {__uint_as_float((unsigned int)word2)};
const float input6[1] = {__uint_as_float((unsigned int)word3)};
const float input7[1] = {__uint_as_float((unsigned int)word4)};
const float input8[1] = {__uint_as_float((unsigned int)word5)};
const float input9[1] = {__uint_as_float((unsigned int)word6)};
const float input10[1] = {__uint_as_float((unsigned int)word7)};
float v0 = input0[index];
float v1 = input1[index];
float v2 = input2[index];
unsigned long long u3 = 0ULL;
float v4 = input6[u3];
unsigned long long u5 = 0ULL;
float v6 = input10[u5];
unsigned long long u7 = 0ULL;
float v8 = input3[u7];
unsigned long long u9 = 0ULL;
float v10 = input4[u9];
float v11 = fabsf(v8);
float v12 = __uint_as_float(2139095040U);
bool p13 = (v11 < v12);
float v14;
if (p13) {
float v15 = __fmul_rn(v1, v8);
v14 = v15;
} else {
float v16 = __fdiv_rn(v1, v10);
v14 = v16;
}
unsigned long long u17 = 0ULL;
float v18 = input5[u17];
float v19 = fabsf(v18);
float v20 = __uint_as_float(2139095040U);
bool p21 = (v19 < v20);
float v22;
if (p21) {
float v23 = __fmul_rn(v2, v18);
v22 = v23;
} else {
float v24 = __fdiv_rn(v2, v4);
v22 = v24;
}
float v25 = fabsf(v22);
float v26 = __uint_as_float(2139095040U);
bool p27 = (v25 < v26);
float v28;
if (p27) {
float v29 = sqrtf(v22);
v28 = v29;
} else {
float v30 = __uint_as_float(0U);
bool p31 = (v30 < v4);
float v32;
if (p31) {
float v33 = sqrtf(v2);
float v34 = sqrtf(v4);
float v35 = __fdiv_rn(v33, v34);
v32 = v35;
} else {
float v36 = sqrtf(v22);
v32 = v36;
}
v28 = v32;
}
unsigned long long u37 = 0ULL;
float v38 = input7[u37];
float v39 = __uint_as_float(1065353216U);
float v40 = __fmaf_rn(v39, v38, v28);
float v41 = __fdiv_rn(v14, v40);
unsigned long long u42 = 0ULL;
float v43 = input9[u42];
unsigned long long u44 = 0ULL;
float v45 = input8[u44];
float v46 = __uint_as_float(0U);
bool p47 = (v45 == v46);
float v48;
if (p47) {
v48 = v0;
} else {
float v49 = __fmaf_rn(v0, v43, v0);
v48 = v49;
}
float v50 = fabsf(v41);
float v51 = __uint_as_float(2139095040U);
bool p52 = (v50 < v51);
bool p53;
if (p52) {
float v54 = __uint_as_float(0U);
bool p55 = (v14 == v54);
bool p56;
if (p55) {
bool p57 = false;
p56 = p57;
} else {
float v58 = fabsf(v41);
float v59 = __uint_as_float(8388608U);
bool p60 = (v58 < v59);
p56 = p60;
}
p53 = p56;
} else {
bool p61 = true;
p53 = p61;
}
float v62 = fabsf(v6);
float v63 = __uint_as_float(2139095040U);
bool p64 = (v62 < v63);
bool p65;
if (p64) {
float v66 = fabsf(v48);
float v67 = __uint_as_float(2139095040U);
bool p68 = (v66 < v67);
p65 = p68;
} else {
bool p69 = false;
p65 = p69;
}
float v70 = __uint_as_float(0U);
bool p71 = (v40 == v70);
bool p72;
if (p71) {
bool p73 = false;
p72 = p73;
} else {
float v74 = fabsf(v14);
float v75 = __uint_as_float(2139095040U);
bool p76 = (v74 < v75);
bool p77;
if (p76) {
float v78 = fabsf(v40);
float v79 = __uint_as_float(2139095040U);
bool p80 = (v78 < v79);
p77 = p80;
} else {
bool p81 = false;
p77 = p81;
}
p72 = p77;
}
bool p82;
if (p65) {
p82 = p72;
} else {
bool p83 = false;
p82 = p83;
}
bool p84;
if (p53) {
p84 = p82;
} else {
bool p85 = false;
p84 = p85;
}
float v86;
if (p84) {
float v87 = __fmul_rn(v14, v6);
float v88 = __fdiv_rn(v6, v40);
float v89 = __uint_as_float(8388608U);
float v90 = fabsf(v87);
bool p91 = (v89 <= v90);
bool p92;
if (p91) {
float v93 = fabsf(v87);
float v94 = __uint_as_float(2139095040U);
bool p95 = (v93 < v94);
p92 = p95;
} else {
bool p96 = false;
p92 = p96;
}
float v97 = __uint_as_float(8388608U);
float v98 = fabsf(v88);
bool p99 = (v97 <= v98);
bool p100;
if (p99) {
float v101 = fabsf(v88);
float v102 = __uint_as_float(2139095040U);
bool p103 = (v101 < v102);
p100 = p103;
} else {
bool p104 = false;
p100 = p104;
}
float v105;
if (p92) {
float v106 = __uint_as_float(1065353216U);
float v107 = __fmul_rn(v87, v106);
float v108 = __fdiv_rn(v107, v40);
v105 = v108;
} else {
float v109;
if (p100) {
float v110 = __uint_as_float(1065353216U);
float v111 = __fmul_rn(v88, v110);
float v112 = __fmul_rn(v14, v111);
v109 = v112;
} else {
float v113 = __uint_as_float(1065353216U);
float v114 = __fmul_rn(v87, v113);
float v115 = __fdiv_rn(v114, v40);
v109 = v115;
}
v105 = v109;
}
float v116 = fabsf(v105);
float v117 = __uint_as_float(2139095040U);
bool p118 = (v116 < v117);
float v119;
if (p118) {
float v120 = __uint_as_float(1065353216U);
float v121 = __fmaf_rn(v120, v105, v48);
v119 = v121;
} else {
float v122 = __fmul_rn(v14, v6);
float v123 = __fdiv_rn(v6, v40);
float v124 = __uint_as_float(8388608U);
float v125 = fabsf(v122);
bool p126 = (v124 <= v125);
bool p127;
if (p126) {
float v128 = fabsf(v122);
float v129 = __uint_as_float(2139095040U);
bool p130 = (v128 < v129);
p127 = p130;
} else {
bool p131 = false;
p127 = p131;
}
float v132 = __uint_as_float(8388608U);
float v133 = fabsf(v123);
bool p134 = (v132 <= v133);
bool p135;
if (p134) {
float v136 = fabsf(v123);
float v137 = __uint_as_float(2139095040U);
bool p138 = (v136 < v137);
p135 = p138;
} else {
bool p139 = false;
p135 = p139;
}
float v140;
if (p127) {
float v141 = __uint_as_float(1048576000U);
float v142 = __fmul_rn(v122, v141);
float v143 = __fdiv_rn(v142, v40);
v140 = v143;
} else {
float v144;
if (p135) {
float v145 = __uint_as_float(1048576000U);
float v146 = __fmul_rn(v123, v145);
float v147 = __fmul_rn(v14, v146);
v144 = v147;
} else {
float v148 = __uint_as_float(1048576000U);
float v149 = __fmul_rn(v122, v148);
float v150 = __fdiv_rn(v149, v40);
v144 = v150;
}
v140 = v144;
}
float v151 = __uint_as_float(1065353216U);
float v152 = __uint_as_float(1048576000U);
float v153 = __fmul_rn(v48, v152);
float v154 = __fmaf_rn(v151, v140, v153);
float v155 = __uint_as_float(1082130432U);
float v156 = __fmul_rn(v154, v155);
v119 = v156;
}
v86 = v119;
} else {
float v157 = __fmaf_rn(v41, v6, v48);
v86 = v157;
}
output[index] = v86;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, const double* input2, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1, unsigned long long word2, unsigned long long word3, unsigned long long word4, unsigned long long word5, unsigned long long word6, unsigned long long word7) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input3[1] = {__longlong_as_double((long long)word0)};
const double input4[1] = {__longlong_as_double((long long)word1)};
const double input5[1] = {__longlong_as_double((long long)word2)};
const double input6[1] = {__longlong_as_double((long long)word3)};
const double input7[1] = {__longlong_as_double((long long)word4)};
const double input8[1] = {__longlong_as_double((long long)word5)};
const double input9[1] = {__longlong_as_double((long long)word6)};
const double input10[1] = {__longlong_as_double((long long)word7)};
double v0 = input0[index];
double v1 = input1[index];
double v2 = input2[index];
unsigned long long u3 = 0ULL;
double v4 = input6[u3];
unsigned long long u5 = 0ULL;
double v6 = input10[u5];
unsigned long long u7 = 0ULL;
double v8 = input3[u7];
unsigned long long u9 = 0ULL;
double v10 = input4[u9];
double v11 = fabs(v8);
double v12 = __longlong_as_double((long long)9218868437227405312ULL);
bool p13 = (v11 < v12);
double v14;
if (p13) {
double v15 = __dmul_rn(v1, v8);
v14 = v15;
} else {
double v16 = __ddiv_rn(v1, v10);
v14 = v16;
}
unsigned long long u17 = 0ULL;
double v18 = input5[u17];
double v19 = fabs(v18);
double v20 = __longlong_as_double((long long)9218868437227405312ULL);
bool p21 = (v19 < v20);
double v22;
if (p21) {
double v23 = __dmul_rn(v2, v18);
v22 = v23;
} else {
double v24 = __ddiv_rn(v2, v4);
v22 = v24;
}
double v25 = fabs(v22);
double v26 = __longlong_as_double((long long)9218868437227405312ULL);
bool p27 = (v25 < v26);
double v28;
if (p27) {
double v29 = sqrt(v22);
v28 = v29;
} else {
double v30 = __longlong_as_double((long long)0ULL);
bool p31 = (v30 < v4);
double v32;
if (p31) {
double v33 = sqrt(v2);
double v34 = sqrt(v4);
double v35 = __ddiv_rn(v33, v34);
v32 = v35;
} else {
double v36 = sqrt(v22);
v32 = v36;
}
v28 = v32;
}
unsigned long long u37 = 0ULL;
double v38 = input7[u37];
double v39 = __longlong_as_double((long long)4607182418800017408ULL);
double v40 = __fma_rn(v39, v38, v28);
double v41 = __ddiv_rn(v14, v40);
unsigned long long u42 = 0ULL;
double v43 = input9[u42];
unsigned long long u44 = 0ULL;
double v45 = input8[u44];
double v46 = __longlong_as_double((long long)0ULL);
bool p47 = (v45 == v46);
double v48;
if (p47) {
v48 = v0;
} else {
double v49 = __fma_rn(v0, v43, v0);
v48 = v49;
}
double v50 = fabs(v41);
double v51 = __longlong_as_double((long long)9218868437227405312ULL);
bool p52 = (v50 < v51);
bool p53;
if (p52) {
double v54 = __longlong_as_double((long long)0ULL);
bool p55 = (v14 == v54);
bool p56;
if (p55) {
bool p57 = false;
p56 = p57;
} else {
double v58 = fabs(v41);
double v59 = __longlong_as_double((long long)4503599627370496ULL);
bool p60 = (v58 < v59);
p56 = p60;
}
p53 = p56;
} else {
bool p61 = true;
p53 = p61;
}
double v62 = fabs(v6);
double v63 = __longlong_as_double((long long)9218868437227405312ULL);
bool p64 = (v62 < v63);
bool p65;
if (p64) {
double v66 = fabs(v48);
double v67 = __longlong_as_double((long long)9218868437227405312ULL);
bool p68 = (v66 < v67);
p65 = p68;
} else {
bool p69 = false;
p65 = p69;
}
double v70 = __longlong_as_double((long long)0ULL);
bool p71 = (v40 == v70);
bool p72;
if (p71) {
bool p73 = false;
p72 = p73;
} else {
double v74 = fabs(v14);
double v75 = __longlong_as_double((long long)9218868437227405312ULL);
bool p76 = (v74 < v75);
bool p77;
if (p76) {
double v78 = fabs(v40);
double v79 = __longlong_as_double((long long)9218868437227405312ULL);
bool p80 = (v78 < v79);
p77 = p80;
} else {
bool p81 = false;
p77 = p81;
}
p72 = p77;
}
bool p82;
if (p65) {
p82 = p72;
} else {
bool p83 = false;
p82 = p83;
}
bool p84;
if (p53) {
p84 = p82;
} else {
bool p85 = false;
p84 = p85;
}
double v86;
if (p84) {
double v87 = __dmul_rn(v14, v6);
double v88 = __ddiv_rn(v6, v40);
double v89 = __longlong_as_double((long long)4503599627370496ULL);
double v90 = fabs(v87);
bool p91 = (v89 <= v90);
bool p92;
if (p91) {
double v93 = fabs(v87);
double v94 = __longlong_as_double((long long)9218868437227405312ULL);
bool p95 = (v93 < v94);
p92 = p95;
} else {
bool p96 = false;
p92 = p96;
}
double v97 = __longlong_as_double((long long)4503599627370496ULL);
double v98 = fabs(v88);
bool p99 = (v97 <= v98);
bool p100;
if (p99) {
double v101 = fabs(v88);
double v102 = __longlong_as_double((long long)9218868437227405312ULL);
bool p103 = (v101 < v102);
p100 = p103;
} else {
bool p104 = false;
p100 = p104;
}
double v105;
if (p92) {
double v106 = __longlong_as_double((long long)4607182418800017408ULL);
double v107 = __dmul_rn(v87, v106);
double v108 = __ddiv_rn(v107, v40);
v105 = v108;
} else {
double v109;
if (p100) {
double v110 = __longlong_as_double((long long)4607182418800017408ULL);
double v111 = __dmul_rn(v88, v110);
double v112 = __dmul_rn(v14, v111);
v109 = v112;
} else {
double v113 = __longlong_as_double((long long)4607182418800017408ULL);
double v114 = __dmul_rn(v87, v113);
double v115 = __ddiv_rn(v114, v40);
v109 = v115;
}
v105 = v109;
}
double v116 = fabs(v105);
double v117 = __longlong_as_double((long long)9218868437227405312ULL);
bool p118 = (v116 < v117);
double v119;
if (p118) {
double v120 = __longlong_as_double((long long)4607182418800017408ULL);
double v121 = __fma_rn(v120, v105, v48);
v119 = v121;
} else {
double v122 = __dmul_rn(v14, v6);
double v123 = __ddiv_rn(v6, v40);
double v124 = __longlong_as_double((long long)4503599627370496ULL);
double v125 = fabs(v122);
bool p126 = (v124 <= v125);
bool p127;
if (p126) {
double v128 = fabs(v122);
double v129 = __longlong_as_double((long long)9218868437227405312ULL);
bool p130 = (v128 < v129);
p127 = p130;
} else {
bool p131 = false;
p127 = p131;
}
double v132 = __longlong_as_double((long long)4503599627370496ULL);
double v133 = fabs(v123);
bool p134 = (v132 <= v133);
bool p135;
if (p134) {
double v136 = fabs(v123);
double v137 = __longlong_as_double((long long)9218868437227405312ULL);
bool p138 = (v136 < v137);
p135 = p138;
} else {
bool p139 = false;
p135 = p139;
}
double v140;
if (p127) {
double v141 = __longlong_as_double((long long)4598175219545276416ULL);
double v142 = __dmul_rn(v122, v141);
double v143 = __ddiv_rn(v142, v40);
v140 = v143;
} else {
double v144;
if (p135) {
double v145 = __longlong_as_double((long long)4598175219545276416ULL);
double v146 = __dmul_rn(v123, v145);
double v147 = __dmul_rn(v14, v146);
v144 = v147;
} else {
double v148 = __longlong_as_double((long long)4598175219545276416ULL);
double v149 = __dmul_rn(v122, v148);
double v150 = __ddiv_rn(v149, v40);
v144 = v150;
}
v140 = v144;
}
double v151 = __longlong_as_double((long long)4607182418800017408ULL);
double v152 = __longlong_as_double((long long)4598175219545276416ULL);
double v153 = __dmul_rn(v48, v152);
double v154 = __fma_rn(v151, v140, v153);
double v155 = __longlong_as_double((long long)4616189618054758400ULL);
double v156 = __dmul_rn(v154, v155);
v119 = v156;
}
v86 = v119;
} else {
double v157 = __fma_rn(v41, v6, v48);
v86 = v157;
}
output[index] = v86;
}
)CUDA"},
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1, unsigned long long word2, unsigned long long word3, unsigned long long word4, unsigned long long word5, unsigned long long word6, unsigned long long word7) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 6ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 6ULL;
unsigned long long index = global - part[0];
float* output = (float*)part[2];
if (index >= part[1]) {
output[index] = __uint_as_float(0U);
return;
}
const float* input0 = (const float*)part[3];
const float* input1 = (const float*)part[4];
const float* input2 = (const float*)part[5];
const float input3[1] = {__uint_as_float((unsigned int)word0)};
const float input4[1] = {__uint_as_float((unsigned int)word1)};
const float input5[1] = {__uint_as_float((unsigned int)word2)};
const float input6[1] = {__uint_as_float((unsigned int)word3)};
const float input7[1] = {__uint_as_float((unsigned int)word4)};
const float input8[1] = {__uint_as_float((unsigned int)word5)};
const float input9[1] = {__uint_as_float((unsigned int)word6)};
const float input10[1] = {__uint_as_float((unsigned int)word7)};
float v0 = input0[index];
float v1 = input1[index];
float v2 = input2[index];
unsigned long long u3 = 0ULL;
float v4 = input6[u3];
unsigned long long u5 = 0ULL;
float v6 = input10[u5];
unsigned long long u7 = 0ULL;
float v8 = input3[u7];
unsigned long long u9 = 0ULL;
float v10 = input4[u9];
float v11 = fabsf(v8);
float v12 = __uint_as_float(2139095040U);
bool p13 = (v11 < v12);
float v14;
if (p13) {
float v15 = __fmul_rn(v1, v8);
v14 = v15;
} else {
float v16 = __fdiv_rn(v1, v10);
v14 = v16;
}
unsigned long long u17 = 0ULL;
float v18 = input5[u17];
float v19 = fabsf(v18);
float v20 = __uint_as_float(2139095040U);
bool p21 = (v19 < v20);
float v22;
if (p21) {
float v23 = __fmul_rn(v2, v18);
v22 = v23;
} else {
float v24 = __fdiv_rn(v2, v4);
v22 = v24;
}
float v25 = fabsf(v22);
float v26 = __uint_as_float(2139095040U);
bool p27 = (v25 < v26);
float v28;
if (p27) {
float v29 = sqrtf(v22);
v28 = v29;
} else {
float v30 = __uint_as_float(0U);
bool p31 = (v30 < v4);
float v32;
if (p31) {
float v33 = sqrtf(v2);
float v34 = sqrtf(v4);
float v35 = __fdiv_rn(v33, v34);
v32 = v35;
} else {
float v36 = sqrtf(v22);
v32 = v36;
}
v28 = v32;
}
unsigned long long u37 = 0ULL;
float v38 = input7[u37];
float v39 = __uint_as_float(1065353216U);
float v40 = __fmaf_rn(v39, v38, v28);
float v41 = __fdiv_rn(v14, v40);
unsigned long long u42 = 0ULL;
float v43 = input9[u42];
unsigned long long u44 = 0ULL;
float v45 = input8[u44];
float v46 = __uint_as_float(0U);
bool p47 = (v45 == v46);
float v48;
if (p47) {
v48 = v0;
} else {
float v49 = __fmaf_rn(v0, v43, v0);
v48 = v49;
}
float v50 = fabsf(v41);
float v51 = __uint_as_float(2139095040U);
bool p52 = (v50 < v51);
bool p53;
if (p52) {
float v54 = __uint_as_float(0U);
bool p55 = (v14 == v54);
bool p56;
if (p55) {
bool p57 = false;
p56 = p57;
} else {
float v58 = fabsf(v41);
float v59 = __uint_as_float(8388608U);
bool p60 = (v58 < v59);
p56 = p60;
}
p53 = p56;
} else {
bool p61 = true;
p53 = p61;
}
float v62 = fabsf(v6);
float v63 = __uint_as_float(2139095040U);
bool p64 = (v62 < v63);
bool p65;
if (p64) {
float v66 = fabsf(v48);
float v67 = __uint_as_float(2139095040U);
bool p68 = (v66 < v67);
p65 = p68;
} else {
bool p69 = false;
p65 = p69;
}
float v70 = __uint_as_float(0U);
bool p71 = (v40 == v70);
bool p72;
if (p71) {
bool p73 = false;
p72 = p73;
} else {
float v74 = fabsf(v14);
float v75 = __uint_as_float(2139095040U);
bool p76 = (v74 < v75);
bool p77;
if (p76) {
float v78 = fabsf(v40);
float v79 = __uint_as_float(2139095040U);
bool p80 = (v78 < v79);
p77 = p80;
} else {
bool p81 = false;
p77 = p81;
}
p72 = p77;
}
bool p82;
if (p65) {
p82 = p72;
} else {
bool p83 = false;
p82 = p83;
}
bool p84;
if (p53) {
p84 = p82;
} else {
bool p85 = false;
p84 = p85;
}
float v86;
if (p84) {
float v87 = __fmul_rn(v14, v6);
float v88 = __fdiv_rn(v6, v40);
float v89 = __uint_as_float(8388608U);
float v90 = fabsf(v87);
bool p91 = (v89 <= v90);
bool p92;
if (p91) {
float v93 = fabsf(v87);
float v94 = __uint_as_float(2139095040U);
bool p95 = (v93 < v94);
p92 = p95;
} else {
bool p96 = false;
p92 = p96;
}
float v97 = __uint_as_float(8388608U);
float v98 = fabsf(v88);
bool p99 = (v97 <= v98);
bool p100;
if (p99) {
float v101 = fabsf(v88);
float v102 = __uint_as_float(2139095040U);
bool p103 = (v101 < v102);
p100 = p103;
} else {
bool p104 = false;
p100 = p104;
}
float v105;
if (p92) {
float v106 = __uint_as_float(1065353216U);
float v107 = __fmul_rn(v87, v106);
float v108 = __fdiv_rn(v107, v40);
v105 = v108;
} else {
float v109;
if (p100) {
float v110 = __uint_as_float(1065353216U);
float v111 = __fmul_rn(v88, v110);
float v112 = __fmul_rn(v14, v111);
v109 = v112;
} else {
float v113 = __uint_as_float(1065353216U);
float v114 = __fmul_rn(v87, v113);
float v115 = __fdiv_rn(v114, v40);
v109 = v115;
}
v105 = v109;
}
float v116 = fabsf(v105);
float v117 = __uint_as_float(2139095040U);
bool p118 = (v116 < v117);
float v119;
if (p118) {
float v120 = __uint_as_float(1065353216U);
float v121 = __fmaf_rn(v120, v105, v48);
v119 = v121;
} else {
float v122 = __fmul_rn(v14, v6);
float v123 = __fdiv_rn(v6, v40);
float v124 = __uint_as_float(8388608U);
float v125 = fabsf(v122);
bool p126 = (v124 <= v125);
bool p127;
if (p126) {
float v128 = fabsf(v122);
float v129 = __uint_as_float(2139095040U);
bool p130 = (v128 < v129);
p127 = p130;
} else {
bool p131 = false;
p127 = p131;
}
float v132 = __uint_as_float(8388608U);
float v133 = fabsf(v123);
bool p134 = (v132 <= v133);
bool p135;
if (p134) {
float v136 = fabsf(v123);
float v137 = __uint_as_float(2139095040U);
bool p138 = (v136 < v137);
p135 = p138;
} else {
bool p139 = false;
p135 = p139;
}
float v140;
if (p127) {
float v141 = __uint_as_float(1048576000U);
float v142 = __fmul_rn(v122, v141);
float v143 = __fdiv_rn(v142, v40);
v140 = v143;
} else {
float v144;
if (p135) {
float v145 = __uint_as_float(1048576000U);
float v146 = __fmul_rn(v123, v145);
float v147 = __fmul_rn(v14, v146);
v144 = v147;
} else {
float v148 = __uint_as_float(1048576000U);
float v149 = __fmul_rn(v122, v148);
float v150 = __fdiv_rn(v149, v40);
v144 = v150;
}
v140 = v144;
}
float v151 = __uint_as_float(1065353216U);
float v152 = __uint_as_float(1048576000U);
float v153 = __fmul_rn(v48, v152);
float v154 = __fmaf_rn(v151, v140, v153);
float v155 = __uint_as_float(1082130432U);
float v156 = __fmul_rn(v154, v155);
v119 = v156;
}
v86 = v119;
} else {
float v157 = __fmaf_rn(v41, v6, v48);
v86 = v157;
}
output[index] = v86;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const unsigned long long* parts, unsigned long long count, unsigned long long total, unsigned long long word0, unsigned long long word1, unsigned long long word2, unsigned long long word3, unsigned long long word4, unsigned long long word5, unsigned long long word6, unsigned long long word7) {
unsigned long long global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (global >= total) return;
unsigned long long low = 0ULL;
unsigned long long high = count;
while (high - low > 1ULL) {
unsigned long long middle = low + (high - low) / 2ULL;
if (parts[middle * 6ULL] <= global) low = middle; else high = middle;
}
const unsigned long long* part = parts + low * 6ULL;
unsigned long long index = global - part[0];
double* output = (double*)part[2];
if (index >= part[1]) {
output[index] = __longlong_as_double((long long)0ULL);
return;
}
const double* input0 = (const double*)part[3];
const double* input1 = (const double*)part[4];
const double* input2 = (const double*)part[5];
const double input3[1] = {__longlong_as_double((long long)word0)};
const double input4[1] = {__longlong_as_double((long long)word1)};
const double input5[1] = {__longlong_as_double((long long)word2)};
const double input6[1] = {__longlong_as_double((long long)word3)};
const double input7[1] = {__longlong_as_double((long long)word4)};
const double input8[1] = {__longlong_as_double((long long)word5)};
const double input9[1] = {__longlong_as_double((long long)word6)};
const double input10[1] = {__longlong_as_double((long long)word7)};
double v0 = input0[index];
double v1 = input1[index];
double v2 = input2[index];
unsigned long long u3 = 0ULL;
double v4 = input6[u3];
unsigned long long u5 = 0ULL;
double v6 = input10[u5];
unsigned long long u7 = 0ULL;
double v8 = input3[u7];
unsigned long long u9 = 0ULL;
double v10 = input4[u9];
double v11 = fabs(v8);
double v12 = __longlong_as_double((long long)9218868437227405312ULL);
bool p13 = (v11 < v12);
double v14;
if (p13) {
double v15 = __dmul_rn(v1, v8);
v14 = v15;
} else {
double v16 = __ddiv_rn(v1, v10);
v14 = v16;
}
unsigned long long u17 = 0ULL;
double v18 = input5[u17];
double v19 = fabs(v18);
double v20 = __longlong_as_double((long long)9218868437227405312ULL);
bool p21 = (v19 < v20);
double v22;
if (p21) {
double v23 = __dmul_rn(v2, v18);
v22 = v23;
} else {
double v24 = __ddiv_rn(v2, v4);
v22 = v24;
}
double v25 = fabs(v22);
double v26 = __longlong_as_double((long long)9218868437227405312ULL);
bool p27 = (v25 < v26);
double v28;
if (p27) {
double v29 = sqrt(v22);
v28 = v29;
} else {
double v30 = __longlong_as_double((long long)0ULL);
bool p31 = (v30 < v4);
double v32;
if (p31) {
double v33 = sqrt(v2);
double v34 = sqrt(v4);
double v35 = __ddiv_rn(v33, v34);
v32 = v35;
} else {
double v36 = sqrt(v22);
v32 = v36;
}
v28 = v32;
}
unsigned long long u37 = 0ULL;
double v38 = input7[u37];
double v39 = __longlong_as_double((long long)4607182418800017408ULL);
double v40 = __fma_rn(v39, v38, v28);
double v41 = __ddiv_rn(v14, v40);
unsigned long long u42 = 0ULL;
double v43 = input9[u42];
unsigned long long u44 = 0ULL;
double v45 = input8[u44];
double v46 = __longlong_as_double((long long)0ULL);
bool p47 = (v45 == v46);
double v48;
if (p47) {
v48 = v0;
} else {
double v49 = __fma_rn(v0, v43, v0);
v48 = v49;
}
double v50 = fabs(v41);
double v51 = __longlong_as_double((long long)9218868437227405312ULL);
bool p52 = (v50 < v51);
bool p53;
if (p52) {
double v54 = __longlong_as_double((long long)0ULL);
bool p55 = (v14 == v54);
bool p56;
if (p55) {
bool p57 = false;
p56 = p57;
} else {
double v58 = fabs(v41);
double v59 = __longlong_as_double((long long)4503599627370496ULL);
bool p60 = (v58 < v59);
p56 = p60;
}
p53 = p56;
} else {
bool p61 = true;
p53 = p61;
}
double v62 = fabs(v6);
double v63 = __longlong_as_double((long long)9218868437227405312ULL);
bool p64 = (v62 < v63);
bool p65;
if (p64) {
double v66 = fabs(v48);
double v67 = __longlong_as_double((long long)9218868437227405312ULL);
bool p68 = (v66 < v67);
p65 = p68;
} else {
bool p69 = false;
p65 = p69;
}
double v70 = __longlong_as_double((long long)0ULL);
bool p71 = (v40 == v70);
bool p72;
if (p71) {
bool p73 = false;
p72 = p73;
} else {
double v74 = fabs(v14);
double v75 = __longlong_as_double((long long)9218868437227405312ULL);
bool p76 = (v74 < v75);
bool p77;
if (p76) {
double v78 = fabs(v40);
double v79 = __longlong_as_double((long long)9218868437227405312ULL);
bool p80 = (v78 < v79);
p77 = p80;
} else {
bool p81 = false;
p77 = p81;
}
p72 = p77;
}
bool p82;
if (p65) {
p82 = p72;
} else {
bool p83 = false;
p82 = p83;
}
bool p84;
if (p53) {
p84 = p82;
} else {
bool p85 = false;
p84 = p85;
}
double v86;
if (p84) {
double v87 = __dmul_rn(v14, v6);
double v88 = __ddiv_rn(v6, v40);
double v89 = __longlong_as_double((long long)4503599627370496ULL);
double v90 = fabs(v87);
bool p91 = (v89 <= v90);
bool p92;
if (p91) {
double v93 = fabs(v87);
double v94 = __longlong_as_double((long long)9218868437227405312ULL);
bool p95 = (v93 < v94);
p92 = p95;
} else {
bool p96 = false;
p92 = p96;
}
double v97 = __longlong_as_double((long long)4503599627370496ULL);
double v98 = fabs(v88);
bool p99 = (v97 <= v98);
bool p100;
if (p99) {
double v101 = fabs(v88);
double v102 = __longlong_as_double((long long)9218868437227405312ULL);
bool p103 = (v101 < v102);
p100 = p103;
} else {
bool p104 = false;
p100 = p104;
}
double v105;
if (p92) {
double v106 = __longlong_as_double((long long)4607182418800017408ULL);
double v107 = __dmul_rn(v87, v106);
double v108 = __ddiv_rn(v107, v40);
v105 = v108;
} else {
double v109;
if (p100) {
double v110 = __longlong_as_double((long long)4607182418800017408ULL);
double v111 = __dmul_rn(v88, v110);
double v112 = __dmul_rn(v14, v111);
v109 = v112;
} else {
double v113 = __longlong_as_double((long long)4607182418800017408ULL);
double v114 = __dmul_rn(v87, v113);
double v115 = __ddiv_rn(v114, v40);
v109 = v115;
}
v105 = v109;
}
double v116 = fabs(v105);
double v117 = __longlong_as_double((long long)9218868437227405312ULL);
bool p118 = (v116 < v117);
double v119;
if (p118) {
double v120 = __longlong_as_double((long long)4607182418800017408ULL);
double v121 = __fma_rn(v120, v105, v48);
v119 = v121;
} else {
double v122 = __dmul_rn(v14, v6);
double v123 = __ddiv_rn(v6, v40);
double v124 = __longlong_as_double((long long)4503599627370496ULL);
double v125 = fabs(v122);
bool p126 = (v124 <= v125);
bool p127;
if (p126) {
double v128 = fabs(v122);
double v129 = __longlong_as_double((long long)9218868437227405312ULL);
bool p130 = (v128 < v129);
p127 = p130;
} else {
bool p131 = false;
p127 = p131;
}
double v132 = __longlong_as_double((long long)4503599627370496ULL);
double v133 = fabs(v123);
bool p134 = (v132 <= v133);
bool p135;
if (p134) {
double v136 = fabs(v123);
double v137 = __longlong_as_double((long long)9218868437227405312ULL);
bool p138 = (v136 < v137);
p135 = p138;
} else {
bool p139 = false;
p135 = p139;
}
double v140;
if (p127) {
double v141 = __longlong_as_double((long long)4598175219545276416ULL);
double v142 = __dmul_rn(v122, v141);
double v143 = __ddiv_rn(v142, v40);
v140 = v143;
} else {
double v144;
if (p135) {
double v145 = __longlong_as_double((long long)4598175219545276416ULL);
double v146 = __dmul_rn(v123, v145);
double v147 = __dmul_rn(v14, v146);
v144 = v147;
} else {
double v148 = __longlong_as_double((long long)4598175219545276416ULL);
double v149 = __dmul_rn(v122, v148);
double v150 = __ddiv_rn(v149, v40);
v144 = v150;
}
v140 = v144;
}
double v151 = __longlong_as_double((long long)4607182418800017408ULL);
double v152 = __longlong_as_double((long long)4598175219545276416ULL);
double v153 = __dmul_rn(v48, v152);
double v154 = __fma_rn(v151, v140, v153);
double v155 = __longlong_as_double((long long)4616189618054758400ULL);
double v156 = __dmul_rn(v154, v155);
v119 = v156;
}
v86 = v119;
} else {
double v157 = __fma_rn(v41, v6, v48);
v86 = v157;
}
output[index] = v86;
}
)CUDA"}};

// Buffer.max: a and b.
inline constexpr Formula max = {
    "max", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v0 == v1);
float v3;
if (p2) {
float v4 = __uint_as_float(0U);
bool p5 = (v0 == v4);
float v6;
if (p5) {
float v7 = __uint_as_float(1065353216U);
float v8 = __fmaf_rn(v7, v1, v0);
v6 = v8;
} else {
bool p9 = isnan(v0);
float v10;
if (p9) {
v10 = v0;
} else {
bool p11 = isnan(v1);
float v12;
if (p11) {
v12 = v1;
} else {
bool p13 = (v0 < v1);
float v14;
if (p13) {
v14 = v1;
} else {
bool p15 = (v1 < v0);
float v16;
if (p15) {
v16 = v0;
} else {
bool p17 = (!isnan(v0) && signbit(v0));
float v18;
if (p17) {
v18 = v1;
} else {
v18 = v0;
}
v16 = v18;
}
v14 = v16;
}
v12 = v14;
}
v10 = v12;
}
v6 = v10;
}
v3 = v6;
} else {
bool p19 = isnan(v0);
float v20;
if (p19) {
v20 = v0;
} else {
bool p21 = isnan(v1);
float v22;
if (p21) {
v22 = v1;
} else {
bool p23 = (v0 < v1);
float v24;
if (p23) {
v24 = v1;
} else {
bool p25 = (v1 < v0);
float v26;
if (p25) {
v26 = v0;
} else {
bool p27 = (!isnan(v0) && signbit(v0));
float v28;
if (p27) {
v28 = v1;
} else {
v28 = v0;
}
v26 = v28;
}
v24 = v26;
}
v22 = v24;
}
v20 = v22;
}
v3 = v20;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v0 == v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)0ULL);
bool p5 = (v0 == v4);
double v6;
if (p5) {
double v7 = __longlong_as_double((long long)4607182418800017408ULL);
double v8 = __fma_rn(v7, v1, v0);
v6 = v8;
} else {
bool p9 = isnan(v0);
double v10;
if (p9) {
v10 = v0;
} else {
bool p11 = isnan(v1);
double v12;
if (p11) {
v12 = v1;
} else {
bool p13 = (v0 < v1);
double v14;
if (p13) {
v14 = v1;
} else {
bool p15 = (v1 < v0);
double v16;
if (p15) {
v16 = v0;
} else {
bool p17 = (!isnan(v0) && signbit(v0));
double v18;
if (p17) {
v18 = v1;
} else {
v18 = v0;
}
v16 = v18;
}
v14 = v16;
}
v12 = v14;
}
v10 = v12;
}
v6 = v10;
}
v3 = v6;
} else {
bool p19 = isnan(v0);
double v20;
if (p19) {
v20 = v0;
} else {
bool p21 = isnan(v1);
double v22;
if (p21) {
v22 = v1;
} else {
bool p23 = (v0 < v1);
double v24;
if (p23) {
v24 = v1;
} else {
bool p25 = (v1 < v0);
double v26;
if (p25) {
v26 = v0;
} else {
bool p27 = (!isnan(v0) && signbit(v0));
double v28;
if (p27) {
v28 = v1;
} else {
v28 = v0;
}
v26 = v28;
}
v24 = v26;
}
v22 = v24;
}
v20 = v22;
}
v3 = v20;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.min: a and b.
inline constexpr Formula min = {
    "min", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v0 == v1);
float v3;
if (p2) {
float v4 = __uint_as_float(0U);
bool p5 = (v0 == v4);
float v6;
if (p5) {
float v7 = __uint_as_float(1065353216U);
float v8 = (-v1);
float v9 = (-v0);
float v10 = __fmaf_rn(v7, v8, v9);
float v11 = (-v10);
v6 = v11;
} else {
bool p12 = isnan(v0);
float v13;
if (p12) {
v13 = v0;
} else {
bool p14 = isnan(v1);
float v15;
if (p14) {
v15 = v1;
} else {
bool p16 = (v0 < v1);
float v17;
if (p16) {
v17 = v0;
} else {
bool p18 = (v1 < v0);
float v19;
if (p18) {
v19 = v1;
} else {
bool p20 = (!isnan(v0) && signbit(v0));
float v21;
if (p20) {
v21 = v0;
} else {
v21 = v1;
}
v19 = v21;
}
v17 = v19;
}
v15 = v17;
}
v13 = v15;
}
v6 = v13;
}
v3 = v6;
} else {
bool p22 = isnan(v0);
float v23;
if (p22) {
v23 = v0;
} else {
bool p24 = isnan(v1);
float v25;
if (p24) {
v25 = v1;
} else {
bool p26 = (v0 < v1);
float v27;
if (p26) {
v27 = v0;
} else {
bool p28 = (v1 < v0);
float v29;
if (p28) {
v29 = v1;
} else {
bool p30 = (!isnan(v0) && signbit(v0));
float v31;
if (p30) {
v31 = v0;
} else {
v31 = v1;
}
v29 = v31;
}
v27 = v29;
}
v25 = v27;
}
v23 = v25;
}
v3 = v23;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v0 == v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)0ULL);
bool p5 = (v0 == v4);
double v6;
if (p5) {
double v7 = __longlong_as_double((long long)4607182418800017408ULL);
double v8 = (-v1);
double v9 = (-v0);
double v10 = __fma_rn(v7, v8, v9);
double v11 = (-v10);
v6 = v11;
} else {
bool p12 = isnan(v0);
double v13;
if (p12) {
v13 = v0;
} else {
bool p14 = isnan(v1);
double v15;
if (p14) {
v15 = v1;
} else {
bool p16 = (v0 < v1);
double v17;
if (p16) {
v17 = v0;
} else {
bool p18 = (v1 < v0);
double v19;
if (p18) {
v19 = v1;
} else {
bool p20 = (!isnan(v0) && signbit(v0));
double v21;
if (p20) {
v21 = v0;
} else {
v21 = v1;
}
v19 = v21;
}
v17 = v19;
}
v15 = v17;
}
v13 = v15;
}
v6 = v13;
}
v3 = v6;
} else {
bool p22 = isnan(v0);
double v23;
if (p22) {
v23 = v0;
} else {
bool p24 = isnan(v1);
double v25;
if (p24) {
v25 = v1;
} else {
bool p26 = (v0 < v1);
double v27;
if (p26) {
v27 = v0;
} else {
bool p28 = (v1 < v0);
double v29;
if (p28) {
v29 = v1;
} else {
bool p30 = (!isnan(v0) && signbit(v0));
double v31;
if (p30) {
v31 = v0;
} else {
v31 = v1;
}
v29 = v31;
}
v27 = v29;
}
v25 = v27;
}
v23 = v25;
}
v3 = v23;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.fmax: a and b.
inline constexpr Formula fmax = {
    "fmax", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = isnan(v1);
float v3;
if (p2) {
v3 = v0;
} else {
bool p4 = isnan(v0);
float v5;
if (p4) {
v5 = v1;
} else {
bool p6 = (v0 == v1);
float v7;
if (p6) {
float v8 = __uint_as_float(0U);
bool p9 = (v0 == v8);
float v10;
if (p9) {
float v11 = __uint_as_float(1065353216U);
float v12 = __fmaf_rn(v11, v1, v0);
v10 = v12;
} else {
bool p13 = isnan(v0);
float v14;
if (p13) {
v14 = v0;
} else {
bool p15 = isnan(v1);
float v16;
if (p15) {
v16 = v1;
} else {
bool p17 = (v0 < v1);
float v18;
if (p17) {
v18 = v1;
} else {
bool p19 = (v1 < v0);
float v20;
if (p19) {
v20 = v0;
} else {
bool p21 = (!isnan(v0) && signbit(v0));
float v22;
if (p21) {
v22 = v1;
} else {
v22 = v0;
}
v20 = v22;
}
v18 = v20;
}
v16 = v18;
}
v14 = v16;
}
v10 = v14;
}
v7 = v10;
} else {
bool p23 = isnan(v0);
float v24;
if (p23) {
v24 = v0;
} else {
bool p25 = isnan(v1);
float v26;
if (p25) {
v26 = v1;
} else {
bool p27 = (v0 < v1);
float v28;
if (p27) {
v28 = v1;
} else {
bool p29 = (v1 < v0);
float v30;
if (p29) {
v30 = v0;
} else {
bool p31 = (!isnan(v0) && signbit(v0));
float v32;
if (p31) {
v32 = v1;
} else {
v32 = v0;
}
v30 = v32;
}
v28 = v30;
}
v26 = v28;
}
v24 = v26;
}
v7 = v24;
}
v5 = v7;
}
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = isnan(v1);
double v3;
if (p2) {
v3 = v0;
} else {
bool p4 = isnan(v0);
double v5;
if (p4) {
v5 = v1;
} else {
bool p6 = (v0 == v1);
double v7;
if (p6) {
double v8 = __longlong_as_double((long long)0ULL);
bool p9 = (v0 == v8);
double v10;
if (p9) {
double v11 = __longlong_as_double((long long)4607182418800017408ULL);
double v12 = __fma_rn(v11, v1, v0);
v10 = v12;
} else {
bool p13 = isnan(v0);
double v14;
if (p13) {
v14 = v0;
} else {
bool p15 = isnan(v1);
double v16;
if (p15) {
v16 = v1;
} else {
bool p17 = (v0 < v1);
double v18;
if (p17) {
v18 = v1;
} else {
bool p19 = (v1 < v0);
double v20;
if (p19) {
v20 = v0;
} else {
bool p21 = (!isnan(v0) && signbit(v0));
double v22;
if (p21) {
v22 = v1;
} else {
v22 = v0;
}
v20 = v22;
}
v18 = v20;
}
v16 = v18;
}
v14 = v16;
}
v10 = v14;
}
v7 = v10;
} else {
bool p23 = isnan(v0);
double v24;
if (p23) {
v24 = v0;
} else {
bool p25 = isnan(v1);
double v26;
if (p25) {
v26 = v1;
} else {
bool p27 = (v0 < v1);
double v28;
if (p27) {
v28 = v1;
} else {
bool p29 = (v1 < v0);
double v30;
if (p29) {
v30 = v0;
} else {
bool p31 = (!isnan(v0) && signbit(v0));
double v32;
if (p31) {
v32 = v1;
} else {
v32 = v0;
}
v30 = v32;
}
v28 = v30;
}
v26 = v28;
}
v24 = v26;
}
v7 = v24;
}
v5 = v7;
}
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.fmin: a and b.
inline constexpr Formula fmin = {
    "fmin", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = isnan(v1);
float v3;
if (p2) {
v3 = v0;
} else {
bool p4 = isnan(v0);
float v5;
if (p4) {
v5 = v1;
} else {
bool p6 = (v0 == v1);
float v7;
if (p6) {
float v8 = __uint_as_float(0U);
bool p9 = (v0 == v8);
float v10;
if (p9) {
float v11 = __uint_as_float(1065353216U);
float v12 = (-v1);
float v13 = (-v0);
float v14 = __fmaf_rn(v11, v12, v13);
float v15 = (-v14);
v10 = v15;
} else {
bool p16 = isnan(v0);
float v17;
if (p16) {
v17 = v0;
} else {
bool p18 = isnan(v1);
float v19;
if (p18) {
v19 = v1;
} else {
bool p20 = (v0 < v1);
float v21;
if (p20) {
v21 = v0;
} else {
bool p22 = (v1 < v0);
float v23;
if (p22) {
v23 = v1;
} else {
bool p24 = (!isnan(v0) && signbit(v0));
float v25;
if (p24) {
v25 = v0;
} else {
v25 = v1;
}
v23 = v25;
}
v21 = v23;
}
v19 = v21;
}
v17 = v19;
}
v10 = v17;
}
v7 = v10;
} else {
bool p26 = isnan(v0);
float v27;
if (p26) {
v27 = v0;
} else {
bool p28 = isnan(v1);
float v29;
if (p28) {
v29 = v1;
} else {
bool p30 = (v0 < v1);
float v31;
if (p30) {
v31 = v0;
} else {
bool p32 = (v1 < v0);
float v33;
if (p32) {
v33 = v1;
} else {
bool p34 = (!isnan(v0) && signbit(v0));
float v35;
if (p34) {
v35 = v0;
} else {
v35 = v1;
}
v33 = v35;
}
v31 = v33;
}
v29 = v31;
}
v27 = v29;
}
v7 = v27;
}
v5 = v7;
}
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = isnan(v1);
double v3;
if (p2) {
v3 = v0;
} else {
bool p4 = isnan(v0);
double v5;
if (p4) {
v5 = v1;
} else {
bool p6 = (v0 == v1);
double v7;
if (p6) {
double v8 = __longlong_as_double((long long)0ULL);
bool p9 = (v0 == v8);
double v10;
if (p9) {
double v11 = __longlong_as_double((long long)4607182418800017408ULL);
double v12 = (-v1);
double v13 = (-v0);
double v14 = __fma_rn(v11, v12, v13);
double v15 = (-v14);
v10 = v15;
} else {
bool p16 = isnan(v0);
double v17;
if (p16) {
v17 = v0;
} else {
bool p18 = isnan(v1);
double v19;
if (p18) {
v19 = v1;
} else {
bool p20 = (v0 < v1);
double v21;
if (p20) {
v21 = v0;
} else {
bool p22 = (v1 < v0);
double v23;
if (p22) {
v23 = v1;
} else {
bool p24 = (!isnan(v0) && signbit(v0));
double v25;
if (p24) {
v25 = v0;
} else {
v25 = v1;
}
v23 = v25;
}
v21 = v23;
}
v19 = v21;
}
v17 = v19;
}
v10 = v17;
}
v7 = v10;
} else {
bool p26 = isnan(v0);
double v27;
if (p26) {
v27 = v0;
} else {
bool p28 = isnan(v1);
double v29;
if (p28) {
v29 = v1;
} else {
bool p30 = (v0 < v1);
double v31;
if (p30) {
v31 = v0;
} else {
bool p32 = (v1 < v0);
double v33;
if (p32) {
v33 = v1;
} else {
bool p34 = (!isnan(v0) && signbit(v0));
double v35;
if (p34) {
v35 = v0;
} else {
v35 = v1;
}
v33 = v35;
}
v31 = v33;
}
v29 = v31;
}
v27 = v29;
}
v7 = v27;
}
v5 = v7;
}
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.relu: x.
inline constexpr Formula relu = {
    "relu", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = __uint_as_float(0U);
bool p2 = (v1 < v0);
float v3;
if (p2) {
v3 = v0;
} else {
bool p4 = isnan(v0);
float v5;
if (p4) {
v5 = v0;
} else {
float v6 = __uint_as_float(0U);
v5 = v6;
}
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = __longlong_as_double((long long)0ULL);
bool p2 = (v1 < v0);
double v3;
if (p2) {
v3 = v0;
} else {
bool p4 = isnan(v0);
double v5;
if (p4) {
v5 = v0;
} else {
double v6 = __longlong_as_double((long long)0ULL);
v5 = v6;
}
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.relu: x and g.
inline constexpr Formula relu_bwd = {
    "relu_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = __uint_as_float(0U);
bool p3 = (v2 < v0);
float v4;
if (p3) {
float v5 = __uint_as_float(1065353216U);
v4 = v5;
} else {
float v6 = __uint_as_float(0U);
v4 = v6;
}
float v7 = __fmul_rn(v4, v1);
output[index] = v7;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = __longlong_as_double((long long)0ULL);
bool p3 = (v2 < v0);
double v4;
if (p3) {
double v5 = __longlong_as_double((long long)4607182418800017408ULL);
v4 = v5;
} else {
double v6 = __longlong_as_double((long long)0ULL);
v4 = v6;
}
double v7 = __dmul_rn(v4, v1);
output[index] = v7;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.abs: x and g.
inline constexpr Formula abs_bwd = {
    "abs_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = __uint_as_float(0U);
bool p3 = (v2 < v0);
float v4;
if (p3) {
float v5 = __uint_as_float(1065353216U);
v4 = v5;
} else {
float v6 = __uint_as_float(0U);
bool p7 = (v0 < v6);
float v8;
if (p7) {
float v9 = __uint_as_float(3212836864U);
v8 = v9;
} else {
v8 = v0;
}
v4 = v8;
}
bool p10 = isnan(v1);
float v11;
if (p10) {
float v12 = __fadd_rn(v1, v1);
v11 = v12;
} else {
float v13 = __fmul_rn(v4, v1);
v11 = v13;
}
output[index] = v11;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = __longlong_as_double((long long)0ULL);
bool p3 = (v2 < v0);
double v4;
if (p3) {
double v5 = __longlong_as_double((long long)4607182418800017408ULL);
v4 = v5;
} else {
double v6 = __longlong_as_double((long long)0ULL);
bool p7 = (v0 < v6);
double v8;
if (p7) {
double v9 = __longlong_as_double((long long)13830554455654793216ULL);
v8 = v9;
} else {
v8 = v0;
}
v4 = v8;
}
bool p10 = isnan(v1);
double v11;
if (p10) {
double v12 = __dadd_rn(v1, v1);
v11 = v12;
} else {
double v13 = __dmul_rn(v4, v1);
v11 = v13;
}
output[index] = v11;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.sqrt x .clampNegative: x.
inline constexpr Formula sqrt_clamp_negative = {
    "sqrt_clamp_negative", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = __uint_as_float(0U);
bool p2 = (v0 <= v1);
float v3;
if (p2) {
float v4 = __uint_as_float(0U);
v3 = v4;
} else {
v3 = v0;
}
float v5 = sqrtf(v3);
output[index] = v5;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = __longlong_as_double((long long)0ULL);
bool p2 = (v0 <= v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)0ULL);
v3 = v4;
} else {
v3 = v0;
}
double v5 = sqrt(v3);
output[index] = v5;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.sqrt x .clampNegative: x and g.
inline constexpr Formula sqrt_clamp_negative_bwd = {
    "sqrt_clamp_negative_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = __uint_as_float(0U);
bool p3 = (v2 < v0);
float v4;
if (p3) {
float v5 = sqrtf(v0);
float v6 = __uint_as_float(1073741824U);
float v7 = __fmul_rn(v5, v6);
float v8 = __fdiv_rn(v1, v7);
v4 = v8;
} else {
float v9 = __uint_as_float(0U);
float v10 = __fmul_rn(v9, v1);
v4 = v10;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = __longlong_as_double((long long)0ULL);
bool p3 = (v2 < v0);
double v4;
if (p3) {
double v5 = sqrt(v0);
double v6 = __longlong_as_double((long long)4611686018427387904ULL);
double v7 = __dmul_rn(v5, v6);
double v8 = __ddiv_rn(v1, v7);
v4 = v8;
} else {
double v9 = __longlong_as_double((long long)0ULL);
double v10 = __dmul_rn(v9, v1);
v4 = v10;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.sqrt: x and g.
inline constexpr Formula sqrt_bwd = {
    "sqrt_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = sqrtf(v0);
float v3 = fabsf(v2);
float v4 = __uint_as_float(1073741824U);
float v5 = __fmul_rn(v3, v4);
float v6 = __fdiv_rn(v1, v5);
output[index] = v6;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = sqrt(v0);
double v3 = fabs(v2);
double v4 = __longlong_as_double((long long)4611686018427387904ULL);
double v5 = __dmul_rn(v3, v4);
double v6 = __ddiv_rn(v1, v5);
output[index] = v6;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.clamp: x; lo and hi.
inline constexpr Formula clamp = {
    "clamp", 1, 2, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
const float input2[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
unsigned long long u1 = 0ULL;
float v2 = input1[u1];
bool p3 = (v0 == v2);
float v4;
if (p3) {
float v5 = __uint_as_float(0U);
bool p6 = (v0 == v5);
float v7;
if (p6) {
float v8 = __uint_as_float(1065353216U);
float v9 = __fmaf_rn(v8, v2, v0);
v7 = v9;
} else {
bool p10 = isnan(v0);
float v11;
if (p10) {
v11 = v0;
} else {
bool p12 = isnan(v2);
float v13;
if (p12) {
v13 = v2;
} else {
bool p14 = (v0 < v2);
float v15;
if (p14) {
v15 = v2;
} else {
bool p16 = (v2 < v0);
float v17;
if (p16) {
v17 = v0;
} else {
bool p18 = (!isnan(v0) && signbit(v0));
float v19;
if (p18) {
v19 = v2;
} else {
v19 = v0;
}
v17 = v19;
}
v15 = v17;
}
v13 = v15;
}
v11 = v13;
}
v7 = v11;
}
v4 = v7;
} else {
bool p20 = isnan(v0);
float v21;
if (p20) {
v21 = v0;
} else {
bool p22 = isnan(v2);
float v23;
if (p22) {
v23 = v2;
} else {
bool p24 = (v0 < v2);
float v25;
if (p24) {
v25 = v2;
} else {
bool p26 = (v2 < v0);
float v27;
if (p26) {
v27 = v0;
} else {
bool p28 = (!isnan(v0) && signbit(v0));
float v29;
if (p28) {
v29 = v2;
} else {
v29 = v0;
}
v27 = v29;
}
v25 = v27;
}
v23 = v25;
}
v21 = v23;
}
v4 = v21;
}
unsigned long long u30 = 0ULL;
float v31 = input2[u30];
bool p32 = (v4 == v31);
float v33;
if (p32) {
float v34 = __uint_as_float(0U);
bool p35 = (v4 == v34);
float v36;
if (p35) {
float v37 = __uint_as_float(1065353216U);
float v38 = (-v31);
float v39 = (-v4);
float v40 = __fmaf_rn(v37, v38, v39);
float v41 = (-v40);
v36 = v41;
} else {
bool p42 = isnan(v4);
float v43;
if (p42) {
v43 = v4;
} else {
bool p44 = isnan(v31);
float v45;
if (p44) {
v45 = v31;
} else {
bool p46 = (v4 < v31);
float v47;
if (p46) {
v47 = v4;
} else {
bool p48 = (v31 < v4);
float v49;
if (p48) {
v49 = v31;
} else {
bool p50 = (!isnan(v4) && signbit(v4));
float v51;
if (p50) {
v51 = v4;
} else {
v51 = v31;
}
v49 = v51;
}
v47 = v49;
}
v45 = v47;
}
v43 = v45;
}
v36 = v43;
}
v33 = v36;
} else {
bool p52 = isnan(v4);
float v53;
if (p52) {
v53 = v4;
} else {
bool p54 = isnan(v31);
float v55;
if (p54) {
v55 = v31;
} else {
bool p56 = (v4 < v31);
float v57;
if (p56) {
v57 = v4;
} else {
bool p58 = (v31 < v4);
float v59;
if (p58) {
v59 = v31;
} else {
bool p60 = (!isnan(v4) && signbit(v4));
float v61;
if (p60) {
v61 = v4;
} else {
v61 = v31;
}
v59 = v61;
}
v57 = v59;
}
v55 = v57;
}
v53 = v55;
}
v33 = v53;
}
output[index] = v33;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
const double input2[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
unsigned long long u1 = 0ULL;
double v2 = input1[u1];
bool p3 = (v0 == v2);
double v4;
if (p3) {
double v5 = __longlong_as_double((long long)0ULL);
bool p6 = (v0 == v5);
double v7;
if (p6) {
double v8 = __longlong_as_double((long long)4607182418800017408ULL);
double v9 = __fma_rn(v8, v2, v0);
v7 = v9;
} else {
bool p10 = isnan(v0);
double v11;
if (p10) {
v11 = v0;
} else {
bool p12 = isnan(v2);
double v13;
if (p12) {
v13 = v2;
} else {
bool p14 = (v0 < v2);
double v15;
if (p14) {
v15 = v2;
} else {
bool p16 = (v2 < v0);
double v17;
if (p16) {
v17 = v0;
} else {
bool p18 = (!isnan(v0) && signbit(v0));
double v19;
if (p18) {
v19 = v2;
} else {
v19 = v0;
}
v17 = v19;
}
v15 = v17;
}
v13 = v15;
}
v11 = v13;
}
v7 = v11;
}
v4 = v7;
} else {
bool p20 = isnan(v0);
double v21;
if (p20) {
v21 = v0;
} else {
bool p22 = isnan(v2);
double v23;
if (p22) {
v23 = v2;
} else {
bool p24 = (v0 < v2);
double v25;
if (p24) {
v25 = v2;
} else {
bool p26 = (v2 < v0);
double v27;
if (p26) {
v27 = v0;
} else {
bool p28 = (!isnan(v0) && signbit(v0));
double v29;
if (p28) {
v29 = v2;
} else {
v29 = v0;
}
v27 = v29;
}
v25 = v27;
}
v23 = v25;
}
v21 = v23;
}
v4 = v21;
}
unsigned long long u30 = 0ULL;
double v31 = input2[u30];
bool p32 = (v4 == v31);
double v33;
if (p32) {
double v34 = __longlong_as_double((long long)0ULL);
bool p35 = (v4 == v34);
double v36;
if (p35) {
double v37 = __longlong_as_double((long long)4607182418800017408ULL);
double v38 = (-v31);
double v39 = (-v4);
double v40 = __fma_rn(v37, v38, v39);
double v41 = (-v40);
v36 = v41;
} else {
bool p42 = isnan(v4);
double v43;
if (p42) {
v43 = v4;
} else {
bool p44 = isnan(v31);
double v45;
if (p44) {
v45 = v31;
} else {
bool p46 = (v4 < v31);
double v47;
if (p46) {
v47 = v4;
} else {
bool p48 = (v31 < v4);
double v49;
if (p48) {
v49 = v31;
} else {
bool p50 = (!isnan(v4) && signbit(v4));
double v51;
if (p50) {
v51 = v4;
} else {
v51 = v31;
}
v49 = v51;
}
v47 = v49;
}
v45 = v47;
}
v43 = v45;
}
v36 = v43;
}
v33 = v36;
} else {
bool p52 = isnan(v4);
double v53;
if (p52) {
v53 = v4;
} else {
bool p54 = isnan(v31);
double v55;
if (p54) {
v55 = v31;
} else {
bool p56 = (v4 < v31);
double v57;
if (p56) {
v57 = v4;
} else {
bool p58 = (v31 < v4);
double v59;
if (p58) {
v59 = v31;
} else {
bool p60 = (!isnan(v4) && signbit(v4));
double v61;
if (p60) {
v61 = v4;
} else {
v61 = v31;
}
v59 = v61;
}
v57 = v59;
}
v55 = v57;
}
v53 = v55;
}
v33 = v53;
}
output[index] = v33;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.clamp: x and g; lo and hi.
inline constexpr Formula clamp_bwd = {
    "clamp_bwd", 2, 2, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
unsigned long long u4 = 0ULL;
float v5 = input3[u4];
bool p6 = (v3 < v0);
float v7;
if (p6) {
bool p8 = (v0 < v5);
float v9;
if (p8) {
float v10 = __uint_as_float(1065353216U);
v9 = v10;
} else {
float v11 = __uint_as_float(0U);
v9 = v11;
}
v7 = v9;
} else {
float v12 = __uint_as_float(0U);
v7 = v12;
}
float v13 = __fmul_rn(v7, v1);
output[index] = v13;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
unsigned long long u4 = 0ULL;
double v5 = input3[u4];
bool p6 = (v3 < v0);
double v7;
if (p6) {
bool p8 = (v0 < v5);
double v9;
if (p8) {
double v10 = __longlong_as_double((long long)4607182418800017408ULL);
v9 = v10;
} else {
double v11 = __longlong_as_double((long long)0ULL);
v9 = v11;
}
v7 = v9;
} else {
double v12 = __longlong_as_double((long long)0ULL);
v7 = v12;
}
double v13 = __dmul_rn(v7, v1);
output[index] = v13;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.nanToNum: x; nan, posinf and neginf.
inline constexpr Formula nan_to_num = {
    "nan_to_num", 1, 3, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1, unsigned long long word2) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
const float input2[1] = {__uint_as_float((unsigned int)word1)};
const float input3[1] = {__uint_as_float((unsigned int)word2)};
float v0 = input0[index];
bool p1 = isnan(v0);
float v2;
if (p1) {
unsigned long long u3 = 0ULL;
float v4 = input1[u3];
v2 = v4;
} else {
float v5 = __uint_as_float(2139095040U);
bool p6 = (v0 == v5);
float v7;
if (p6) {
unsigned long long u8 = 0ULL;
float v9 = input2[u8];
v7 = v9;
} else {
float v10 = __uint_as_float(4286578688U);
bool p11 = (v0 == v10);
float v12;
if (p11) {
unsigned long long u13 = 0ULL;
float v14 = input3[u13];
v12 = v14;
} else {
v12 = v0;
}
v7 = v12;
}
v2 = v7;
}
output[index] = v2;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1, unsigned long long word2) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
const double input2[1] = {__longlong_as_double((long long)word1)};
const double input3[1] = {__longlong_as_double((long long)word2)};
double v0 = input0[index];
bool p1 = isnan(v0);
double v2;
if (p1) {
unsigned long long u3 = 0ULL;
double v4 = input1[u3];
v2 = v4;
} else {
double v5 = __longlong_as_double((long long)9218868437227405312ULL);
bool p6 = (v0 == v5);
double v7;
if (p6) {
unsigned long long u8 = 0ULL;
double v9 = input2[u8];
v7 = v9;
} else {
double v10 = __longlong_as_double((long long)18442240474082181120ULL);
bool p11 = (v0 == v10);
double v12;
if (p11) {
unsigned long long u13 = 0ULL;
double v14 = input3[u13];
v12 = v14;
} else {
v12 = v0;
}
v7 = v12;
}
v2 = v7;
}
output[index] = v2;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.nanToNum: x and g.
inline constexpr Formula nan_to_num_bwd = {
    "nan_to_num_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = isnan(v0);
float v3;
if (p2) {
float v4 = __uint_as_float(0U);
v3 = v4;
} else {
float v5 = __uint_as_float(2139095040U);
bool p6 = (v0 == v5);
float v7;
if (p6) {
float v8 = __uint_as_float(0U);
v7 = v8;
} else {
float v9 = __uint_as_float(4286578688U);
bool p10 = (v0 == v9);
float v11;
if (p10) {
float v12 = __uint_as_float(0U);
v11 = v12;
} else {
v11 = v1;
}
v7 = v11;
}
v3 = v7;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = isnan(v0);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)0ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)9218868437227405312ULL);
bool p6 = (v0 == v5);
double v7;
if (p6) {
double v8 = __longlong_as_double((long long)0ULL);
v7 = v8;
} else {
double v9 = __longlong_as_double((long long)18442240474082181120ULL);
bool p10 = (v0 == v9);
double v11;
if (p10) {
double v12 = __longlong_as_double((long long)0ULL);
v11 = v12;
} else {
v11 = v1;
}
v7 = v11;
}
v3 = v7;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.divCount: x; n.
inline constexpr Formula quotient = {
    "quotient", 1, 1, false,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
unsigned long long u1 = 0ULL;
float v2 = input1[u1];
float v3 = __fdiv_rn(v0, v2);
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
unsigned long long u1 = 0ULL;
double v2 = input1[u1];
double v3 = __ddiv_rn(v0, v2);
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.dropout: x and u; p and 1 - p.
inline constexpr Formula dropout = {
    "dropout", 2, 2, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
unsigned long long u4 = 0ULL;
float v5 = input3[u4];
float v6 = __uint_as_float(1065353216U);
bool p7 = (v6 <= v3);
float v8;
if (p7) {
float v9 = __uint_as_float(0U);
v8 = v9;
} else {
bool p10 = (v3 <= v1);
float v11;
if (p10) {
float v12 = __fdiv_rn(v0, v5);
v11 = v12;
} else {
float v13 = __uint_as_float(0U);
float v14 = __fmul_rn(v0, v13);
v11 = v14;
}
v8 = v11;
}
output[index] = v8;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
unsigned long long u4 = 0ULL;
double v5 = input3[u4];
double v6 = __longlong_as_double((long long)4607182418800017408ULL);
bool p7 = (v6 <= v3);
double v8;
if (p7) {
double v9 = __longlong_as_double((long long)0ULL);
v8 = v9;
} else {
bool p10 = (v3 <= v1);
double v11;
if (p10) {
double v12 = __ddiv_rn(v0, v5);
v11 = v12;
} else {
double v13 = __longlong_as_double((long long)0ULL);
double v14 = __dmul_rn(v0, v13);
v11 = v14;
}
v8 = v11;
}
output[index] = v8;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullbacks of Buffer.max to a and of Buffer.min to b: a, b and g.
inline constexpr Formula larger_share = {
    "larger_share", 3, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, const float* input2, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = input2[index];
bool p3 = (v1 < v0);
float v4;
if (p3) {
v4 = v2;
} else {
bool p5 = (v0 < v1);
float v6;
if (p5) {
float v7 = __uint_as_float(0U);
v6 = v7;
} else {
float v8 = __uint_as_float(1056964608U);
float v9 = __fmul_rn(v8, v2);
v6 = v9;
}
v4 = v6;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, const double* input2, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = input2[index];
bool p3 = (v1 < v0);
double v4;
if (p3) {
v4 = v2;
} else {
bool p5 = (v0 < v1);
double v6;
if (p5) {
double v7 = __longlong_as_double((long long)0ULL);
v6 = v7;
} else {
double v8 = __longlong_as_double((long long)4602678819172646912ULL);
double v9 = __dmul_rn(v8, v2);
v6 = v9;
}
v4 = v6;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullbacks of Buffer.min to a and of Buffer.max to b: a, b and g.
inline constexpr Formula smaller_share = {
    "smaller_share", 3, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, const float* input2, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = input2[index];
bool p3 = (v0 < v1);
float v4;
if (p3) {
v4 = v2;
} else {
bool p5 = (v1 < v0);
float v6;
if (p5) {
float v7 = __uint_as_float(0U);
v6 = v7;
} else {
float v8 = __uint_as_float(1056964608U);
float v9 = __fmul_rn(v8, v2);
v6 = v9;
}
v4 = v6;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, const double* input2, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = input2[index];
bool p3 = (v0 < v1);
double v4;
if (p3) {
v4 = v2;
} else {
bool p5 = (v1 < v0);
double v6;
if (p5) {
double v7 = __longlong_as_double((long long)0ULL);
v6 = v7;
} else {
double v8 = __longlong_as_double((long long)4602678819172646912ULL);
double v9 = __dmul_rn(v8, v2);
v6 = v9;
}
v4 = v6;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the slope of Tensor.huberLossBackward: d; delta.
inline constexpr Formula huber_slope = {
    "huber_slope", 1, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
unsigned long long u1 = 0ULL;
float v2 = input1[u1];
float v3 = __uint_as_float(0U);
bool p4 = (v3 < v0);
float v5;
if (p4) {
v5 = v0;
} else {
float v6 = (-v0);
v5 = v6;
}
bool p7 = (v5 < v2);
float v8;
if (p7) {
v8 = v0;
} else {
float v9 = __uint_as_float(0U);
bool p10 = (v9 < v0);
float v11;
if (p10) {
v11 = v2;
} else {
float v12 = __uint_as_float(0U);
bool p13 = (v0 < v12);
float v14;
if (p13) {
float v15 = (-v2);
v14 = v15;
} else {
float v16 = __uint_as_float(0U);
v14 = v16;
}
v11 = v14;
}
v8 = v11;
}
output[index] = v8;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
unsigned long long u1 = 0ULL;
double v2 = input1[u1];
double v3 = __longlong_as_double((long long)0ULL);
bool p4 = (v3 < v0);
double v5;
if (p4) {
v5 = v0;
} else {
double v6 = (-v0);
v5 = v6;
}
bool p7 = (v5 < v2);
double v8;
if (p7) {
v8 = v0;
} else {
double v9 = __longlong_as_double((long long)0ULL);
bool p10 = (v9 < v0);
double v11;
if (p10) {
v11 = v2;
} else {
double v12 = __longlong_as_double((long long)0ULL);
bool p13 = (v0 < v12);
double v14;
if (p13) {
double v15 = (-v2);
v14 = v15;
} else {
double v16 = __longlong_as_double((long long)0ULL);
v14 = v16;
}
v11 = v14;
}
v8 = v11;
}
output[index] = v8;
}
)CUDA"},
    {nullptr, nullptr}};

// Huber.term: p and t; delta.
inline constexpr Formula huber_terms = {
    "huber_terms", 2, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
float v4 = __uint_as_float(1056964608U);
float v5 = __fmul_rn(v3, v4);
float v6 = __uint_as_float(3212836864U);
float v7 = __fmaf_rn(v6, v1, v0);
float v8 = fabsf(v7);
float v9 = __uint_as_float(3212836864U);
float v10 = __fmaf_rn(v9, v5, v8);
float v11 = __fmul_rn(v3, v10);
float v12 = __uint_as_float(3212836864U);
float v13 = __fmul_rn(v3, v1);
float v14 = __fmul_rn(v3, v0);
float v15 = __fmaf_rn(v12, v13, v14);
float v16 = fabsf(v15);
float v17 = fabsf(v7);
float v18 = __uint_as_float(2139095040U);
bool p19 = (v17 < v18);
float v20;
if (p19) {
v20 = v11;
} else {
float v21 = __uint_as_float(0U);
bool p22 = (v21 < v3);
float v23;
if (p22) {
float v24 = fabsf(v16);
float v25 = __uint_as_float(2139095040U);
bool p26 = (v24 < v25);
float v27;
if (p26) {
float v28 = __uint_as_float(3212836864U);
float v29 = __fmul_rn(v5, v3);
float v30 = __fmaf_rn(v28, v29, v16);
v27 = v30;
} else {
v27 = v11;
}
v23 = v27;
} else {
v23 = v11;
}
v20 = v23;
}
bool p31 = (v8 < v3);
float v32;
if (p31) {
float v33 = __uint_as_float(1056964608U);
float v34 = __fmul_rn(v8, v33);
float v35 = __fmul_rn(v34, v8);
v32 = v35;
} else {
v32 = v20;
}
output[index] = v32;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
double v4 = __longlong_as_double((long long)4602678819172646912ULL);
double v5 = __dmul_rn(v3, v4);
double v6 = __longlong_as_double((long long)13830554455654793216ULL);
double v7 = __fma_rn(v6, v1, v0);
double v8 = fabs(v7);
double v9 = __longlong_as_double((long long)13830554455654793216ULL);
double v10 = __fma_rn(v9, v5, v8);
double v11 = __dmul_rn(v3, v10);
double v12 = __longlong_as_double((long long)13830554455654793216ULL);
double v13 = __dmul_rn(v3, v1);
double v14 = __dmul_rn(v3, v0);
double v15 = __fma_rn(v12, v13, v14);
double v16 = fabs(v15);
double v17 = fabs(v7);
double v18 = __longlong_as_double((long long)9218868437227405312ULL);
bool p19 = (v17 < v18);
double v20;
if (p19) {
v20 = v11;
} else {
double v21 = __longlong_as_double((long long)0ULL);
bool p22 = (v21 < v3);
double v23;
if (p22) {
double v24 = fabs(v16);
double v25 = __longlong_as_double((long long)9218868437227405312ULL);
bool p26 = (v24 < v25);
double v27;
if (p26) {
double v28 = __longlong_as_double((long long)13830554455654793216ULL);
double v29 = __dmul_rn(v5, v3);
double v30 = __fma_rn(v28, v29, v16);
v27 = v30;
} else {
v27 = v11;
}
v23 = v27;
} else {
v23 = v11;
}
v20 = v23;
}
bool p31 = (v8 < v3);
double v32;
if (p31) {
double v33 = __longlong_as_double((long long)4602678819172646912ULL);
double v34 = __dmul_rn(v8, v33);
double v35 = __dmul_rn(v34, v8);
v32 = v35;
} else {
v32 = v20;
}
output[index] = v32;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.lt: a and b.
inline constexpr Formula lt = {
    "lt", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v0 < v1);
float v3;
if (p2) {
float v4 = __uint_as_float(1065353216U);
v3 = v4;
} else {
float v5 = __uint_as_float(0U);
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v0 < v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)4607182418800017408ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)0ULL);
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.le: a and b.
inline constexpr Formula le = {
    "le", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v0 <= v1);
float v3;
if (p2) {
float v4 = __uint_as_float(1065353216U);
v3 = v4;
} else {
float v5 = __uint_as_float(0U);
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v0 <= v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)4607182418800017408ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)0ULL);
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.gt: a and b.
inline constexpr Formula gt = {
    "gt", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v1 < v0);
float v3;
if (p2) {
float v4 = __uint_as_float(1065353216U);
v3 = v4;
} else {
float v5 = __uint_as_float(0U);
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v1 < v0);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)4607182418800017408ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)0ULL);
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.ge: a and b.
inline constexpr Formula ge = {
    "ge", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v1 <= v0);
float v3;
if (p2) {
float v4 = __uint_as_float(1065353216U);
v3 = v4;
} else {
float v5 = __uint_as_float(0U);
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v1 <= v0);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)4607182418800017408ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)0ULL);
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.eq: a and b.
inline constexpr Formula eq = {
    "eq", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v0 == v1);
float v3;
if (p2) {
float v4 = __uint_as_float(1065353216U);
v3 = v4;
} else {
float v5 = __uint_as_float(0U);
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v0 == v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)4607182418800017408ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)0ULL);
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.ne: a and b.
inline constexpr Formula ne = {
    "ne", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = (v0 == v1);
float v3;
if (p2) {
float v4 = __uint_as_float(0U);
v3 = v4;
} else {
float v5 = __uint_as_float(1065353216U);
v3 = v5;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = (v0 == v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)0ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)4607182418800017408ULL);
v3 = v5;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.isnan: x.
inline constexpr Formula isnan = {
    "isnan", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
bool p1 = isnan(v0);
float v2;
if (p1) {
float v3 = __uint_as_float(1065353216U);
v2 = v3;
} else {
float v4 = __uint_as_float(0U);
v2 = v4;
}
output[index] = v2;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
bool p1 = isnan(v0);
double v2;
if (p1) {
double v3 = __longlong_as_double((long long)4607182418800017408ULL);
v2 = v3;
} else {
double v4 = __longlong_as_double((long long)0ULL);
v2 = v4;
}
output[index] = v2;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.isinf: x.
inline constexpr Formula isinf = {
    "isinf", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = __uint_as_float(2139095040U);
bool p2 = (v0 == v1);
float v3;
if (p2) {
float v4 = __uint_as_float(1065353216U);
v3 = v4;
} else {
float v5 = __uint_as_float(4286578688U);
bool p6 = (v0 == v5);
float v7;
if (p6) {
float v8 = __uint_as_float(1065353216U);
v7 = v8;
} else {
float v9 = __uint_as_float(0U);
v7 = v9;
}
v3 = v7;
}
output[index] = v3;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = __longlong_as_double((long long)9218868437227405312ULL);
bool p2 = (v0 == v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)4607182418800017408ULL);
v3 = v4;
} else {
double v5 = __longlong_as_double((long long)18442240474082181120ULL);
bool p6 = (v0 == v5);
double v7;
if (p6) {
double v8 = __longlong_as_double((long long)4607182418800017408ULL);
v7 = v8;
} else {
double v9 = __longlong_as_double((long long)0ULL);
v7 = v9;
}
v3 = v7;
}
output[index] = v3;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.isfinite: x.
inline constexpr Formula isfinite = {
    "isfinite", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = fabsf(v0);
float v2 = __uint_as_float(2139095040U);
bool p3 = (v1 < v2);
float v4;
if (p3) {
float v5 = __uint_as_float(1065353216U);
v4 = v5;
} else {
float v6 = __uint_as_float(0U);
v4 = v6;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = fabs(v0);
double v2 = __longlong_as_double((long long)9218868437227405312ULL);
bool p3 = (v1 < v2);
double v4;
if (p3) {
double v5 = __longlong_as_double((long long)4607182418800017408ULL);
v4 = v5;
} else {
double v6 = __longlong_as_double((long long)0ULL);
v4 = v6;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.mask: a and b.
inline constexpr Formula mask = {
    "mask", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = __uint_as_float(0U);
bool p3 = (v1 == v2);
float v4;
if (p3) {
float v5 = __uint_as_float(0U);
v4 = v5;
} else {
v4 = v0;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = __longlong_as_double((long long)0ULL);
bool p3 = (v1 == v2);
double v4;
if (p3) {
double v5 = __longlong_as_double((long long)0ULL);
v4 = v5;
} else {
v4 = v0;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.select: a, b and c.
inline constexpr Formula select = {
    "select", 3, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, const float* input2, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = input2[index];
float v3 = __uint_as_float(0U);
bool p4 = (v0 == v3);
float v5;
if (p4) {
v5 = v2;
} else {
v5 = v1;
}
output[index] = v5;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, const double* input2, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = input2[index];
double v3 = __longlong_as_double((long long)0ULL);
bool p4 = (v0 == v3);
double v5;
if (p4) {
v5 = v2;
} else {
v5 = v1;
}
output[index] = v5;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.axpy: a and b; c.
inline constexpr Formula axpy = {
    "axpy", 2, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
float v4 = __fmaf_rn(v1, v3, v0);
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
double v4 = __fma_rn(v1, v3, v0);
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.scaledProdExp: x and y; c.
inline constexpr Formula scaled_prod_exp = {
    "scaled_prod_exp", 2, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
float v4 = __fmul_rn(v0, v3);
float v5 = __fmul_rn(v4, v1);
float v6 = expf(v5);
output[index] = v6;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
double v4 = __dmul_rn(v0, v3);
double v5 = __dmul_rn(v4, v1);
double v6 = exp(v5);
output[index] = v6;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.sigmoid: x.
inline constexpr Formula sigmoid = {
    "sigmoid", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = fabsf(v0);
float v2 = (-v1);
float v3 = expf(v2);
float v4 = __uint_as_float(1065353216U);
float v5 = __fadd_rn(v3, v4);
float v6 = __uint_as_float(0U);
bool p7 = (v6 < v0);
float v8;
if (p7) {
float v9 = __uint_as_float(1065353216U);
float v10 = __fdiv_rn(v9, v5);
v8 = v10;
} else {
float v11 = __fdiv_rn(v3, v5);
v8 = v11;
}
output[index] = v8;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = fabs(v0);
double v2 = (-v1);
double v3 = exp(v2);
double v4 = __longlong_as_double((long long)4607182418800017408ULL);
double v5 = __dadd_rn(v3, v4);
double v6 = __longlong_as_double((long long)0ULL);
bool p7 = (v6 < v0);
double v8;
if (p7) {
double v9 = __longlong_as_double((long long)4607182418800017408ULL);
double v10 = __ddiv_rn(v9, v5);
v8 = v10;
} else {
double v11 = __ddiv_rn(v3, v5);
v8 = v11;
}
output[index] = v8;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.silu: x.
inline constexpr Formula silu = {
    "silu", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
bool p1 = isnan(v0);
float v2;
if (p1) {
v2 = v0;
} else {
bool p3 = false;
float v4;
if (p3) {
float v5 = __uint_as_float(0U);
v4 = v5;
} else {
float v6 = __uint_as_float(0U);
bool p7 = (v0 < v6);
float v8;
if (p7) {
v8 = v0;
} else {
float v9 = __uint_as_float(0U);
bool p10 = (v9 < v0);
float v11;
if (p10) {
float v12 = __uint_as_float(0U);
v11 = v12;
} else {
bool p13 = (!isnan(v0) && signbit(v0));
float v14;
if (p13) {
v14 = v0;
} else {
float v15 = __uint_as_float(0U);
v14 = v15;
}
v11 = v14;
}
v8 = v11;
}
v4 = v8;
}
v2 = v4;
}
float v16 = __uint_as_float(1056964608U);
float v17 = __fmul_rn(v2, v16);
float v18 = expf(v17);
float v19 = __fmul_rn(v0, v18);
float v20 = __fmul_rn(v19, v18);
float v21 = __uint_as_float(1065353216U);
float v22 = __uint_as_float(1065353216U);
float v23 = __fmul_rn(v18, v18);
float v24 = __fmaf_rn(v21, v22, v23);
float v25 = __fdiv_rn(v20, v24);
float v26 = fabsf(v0);
float v27 = (-v26);
float v28 = expf(v27);
float v29 = __uint_as_float(1065353216U);
float v30 = __fadd_rn(v28, v29);
float v31 = __uint_as_float(0U);
bool p32 = (v31 < v0);
float v33;
if (p32) {
float v34 = __uint_as_float(1065353216U);
float v35 = __fdiv_rn(v34, v30);
v33 = v35;
} else {
float v36 = __fdiv_rn(v28, v30);
v33 = v36;
}
float v37 = __uint_as_float(0U);
bool p38 = (v37 < v0);
float v39;
if (p38) {
float v40 = __fmul_rn(v0, v33);
v39 = v40;
} else {
v39 = v25;
}
output[index] = v39;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
bool p1 = isnan(v0);
double v2;
if (p1) {
v2 = v0;
} else {
bool p3 = false;
double v4;
if (p3) {
double v5 = __longlong_as_double((long long)0ULL);
v4 = v5;
} else {
double v6 = __longlong_as_double((long long)0ULL);
bool p7 = (v0 < v6);
double v8;
if (p7) {
v8 = v0;
} else {
double v9 = __longlong_as_double((long long)0ULL);
bool p10 = (v9 < v0);
double v11;
if (p10) {
double v12 = __longlong_as_double((long long)0ULL);
v11 = v12;
} else {
bool p13 = (!isnan(v0) && signbit(v0));
double v14;
if (p13) {
v14 = v0;
} else {
double v15 = __longlong_as_double((long long)0ULL);
v14 = v15;
}
v11 = v14;
}
v8 = v11;
}
v4 = v8;
}
v2 = v4;
}
double v16 = __longlong_as_double((long long)4602678819172646912ULL);
double v17 = __dmul_rn(v2, v16);
double v18 = exp(v17);
double v19 = __dmul_rn(v0, v18);
double v20 = __dmul_rn(v19, v18);
double v21 = __longlong_as_double((long long)4607182418800017408ULL);
double v22 = __longlong_as_double((long long)4607182418800017408ULL);
double v23 = __dmul_rn(v18, v18);
double v24 = __fma_rn(v21, v22, v23);
double v25 = __ddiv_rn(v20, v24);
double v26 = fabs(v0);
double v27 = (-v26);
double v28 = exp(v27);
double v29 = __longlong_as_double((long long)4607182418800017408ULL);
double v30 = __dadd_rn(v28, v29);
double v31 = __longlong_as_double((long long)0ULL);
bool p32 = (v31 < v0);
double v33;
if (p32) {
double v34 = __longlong_as_double((long long)4607182418800017408ULL);
double v35 = __ddiv_rn(v34, v30);
v33 = v35;
} else {
double v36 = __ddiv_rn(v28, v30);
v33 = v36;
}
double v37 = __longlong_as_double((long long)0ULL);
bool p38 = (v37 < v0);
double v39;
if (p38) {
double v40 = __dmul_rn(v0, v33);
v39 = v40;
} else {
v39 = v25;
}
output[index] = v39;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.siluBackward: x and g.
inline constexpr Formula silu_bwd = {
    "silu_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = isnan(v0);
float v3;
if (p2) {
v3 = v0;
} else {
bool p4 = false;
float v5;
if (p4) {
float v6 = __uint_as_float(0U);
v5 = v6;
} else {
float v7 = __uint_as_float(0U);
bool p8 = (v0 < v7);
float v9;
if (p8) {
v9 = v0;
} else {
float v10 = __uint_as_float(0U);
bool p11 = (v10 < v0);
float v12;
if (p11) {
float v13 = __uint_as_float(0U);
v12 = v13;
} else {
bool p14 = (!isnan(v0) && signbit(v0));
float v15;
if (p14) {
v15 = v0;
} else {
float v16 = __uint_as_float(0U);
v15 = v16;
}
v12 = v15;
}
v9 = v12;
}
v5 = v9;
}
v3 = v5;
}
float v17 = __uint_as_float(1056964608U);
float v18 = __fmul_rn(v3, v17);
float v19 = expf(v18);
float v20 = __uint_as_float(1065353216U);
float v21 = __uint_as_float(1065353216U);
float v22 = __fmul_rn(v19, v19);
float v23 = __fmaf_rn(v20, v21, v22);
float v24 = __uint_as_float(1065353216U);
float v25 = __fmaf_rn(v24, v23, v0);
float v26 = __fmul_rn(v25, v19);
float v27 = __fmul_rn(v26, v19);
float v28 = __fmul_rn(v23, v23);
float v29 = __fdiv_rn(v27, v28);
float v30 = fabsf(v0);
float v31 = (-v30);
float v32 = expf(v31);
float v33 = __uint_as_float(1065353216U);
float v34 = __uint_as_float(1065353216U);
float v35 = __fmaf_rn(v33, v34, v32);
float v36 = __uint_as_float(1065353216U);
float v37 = __fmul_rn(v35, v35);
float v38 = __fdiv_rn(v32, v37);
float v39 = __fmul_rn(v0, v38);
float v40 = __uint_as_float(1065353216U);
float v41 = __fdiv_rn(v40, v35);
float v42 = __fmaf_rn(v36, v39, v41);
float v43 = __uint_as_float(0U);
bool p44 = (v43 < v0);
float v45;
if (p44) {
v45 = v42;
} else {
v45 = v29;
}
bool p46 = isnan(v1);
float v47;
if (p46) {
float v48 = __fadd_rn(v1, v1);
v47 = v48;
} else {
float v49 = __fmul_rn(v45, v1);
v47 = v49;
}
output[index] = v47;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = isnan(v0);
double v3;
if (p2) {
v3 = v0;
} else {
bool p4 = false;
double v5;
if (p4) {
double v6 = __longlong_as_double((long long)0ULL);
v5 = v6;
} else {
double v7 = __longlong_as_double((long long)0ULL);
bool p8 = (v0 < v7);
double v9;
if (p8) {
v9 = v0;
} else {
double v10 = __longlong_as_double((long long)0ULL);
bool p11 = (v10 < v0);
double v12;
if (p11) {
double v13 = __longlong_as_double((long long)0ULL);
v12 = v13;
} else {
bool p14 = (!isnan(v0) && signbit(v0));
double v15;
if (p14) {
v15 = v0;
} else {
double v16 = __longlong_as_double((long long)0ULL);
v15 = v16;
}
v12 = v15;
}
v9 = v12;
}
v5 = v9;
}
v3 = v5;
}
double v17 = __longlong_as_double((long long)4602678819172646912ULL);
double v18 = __dmul_rn(v3, v17);
double v19 = exp(v18);
double v20 = __longlong_as_double((long long)4607182418800017408ULL);
double v21 = __longlong_as_double((long long)4607182418800017408ULL);
double v22 = __dmul_rn(v19, v19);
double v23 = __fma_rn(v20, v21, v22);
double v24 = __longlong_as_double((long long)4607182418800017408ULL);
double v25 = __fma_rn(v24, v23, v0);
double v26 = __dmul_rn(v25, v19);
double v27 = __dmul_rn(v26, v19);
double v28 = __dmul_rn(v23, v23);
double v29 = __ddiv_rn(v27, v28);
double v30 = fabs(v0);
double v31 = (-v30);
double v32 = exp(v31);
double v33 = __longlong_as_double((long long)4607182418800017408ULL);
double v34 = __longlong_as_double((long long)4607182418800017408ULL);
double v35 = __fma_rn(v33, v34, v32);
double v36 = __longlong_as_double((long long)4607182418800017408ULL);
double v37 = __dmul_rn(v35, v35);
double v38 = __ddiv_rn(v32, v37);
double v39 = __dmul_rn(v0, v38);
double v40 = __longlong_as_double((long long)4607182418800017408ULL);
double v41 = __ddiv_rn(v40, v35);
double v42 = __fma_rn(v36, v39, v41);
double v43 = __longlong_as_double((long long)0ULL);
bool p44 = (v43 < v0);
double v45;
if (p44) {
v45 = v42;
} else {
v45 = v29;
}
bool p46 = isnan(v1);
double v47;
if (p46) {
double v48 = __dadd_rn(v1, v1);
v47 = v48;
} else {
double v49 = __dmul_rn(v45, v1);
v47 = v49;
}
output[index] = v47;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.gelu: x; kappa and beta.
inline constexpr Formula gelu = {
    "gelu", 1, 2, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
const float input2[1] = {__uint_as_float((unsigned int)word1)};
float v0 = input0[index];
unsigned long long u1 = 0ULL;
float v2 = input1[u1];
unsigned long long u3 = 0ULL;
float v4 = input2[u3];
float v5 = __uint_as_float(1056964608U);
float v6 = __fmul_rn(v0, v5);
float v7 = __uint_as_float(1065353216U);
float v8 = __uint_as_float(1065353216U);
float v9 = __uint_as_float(1065353216U);
float v10 = __fmul_rn(v0, v0);
float v11 = __fmul_rn(v10, v0);
float v12 = __fmul_rn(v11, v2);
float v13 = __fmaf_rn(v9, v12, v0);
float v14 = __fmul_rn(v13, v4);
float v15 = tanhf(v14);
float v16 = __fmaf_rn(v7, v8, v15);
float v17 = __fmul_rn(v6, v16);
output[index] = v17;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
const double input2[1] = {__longlong_as_double((long long)word1)};
double v0 = input0[index];
unsigned long long u1 = 0ULL;
double v2 = input1[u1];
unsigned long long u3 = 0ULL;
double v4 = input2[u3];
double v5 = __longlong_as_double((long long)4602678819172646912ULL);
double v6 = __dmul_rn(v0, v5);
double v7 = __longlong_as_double((long long)4607182418800017408ULL);
double v8 = __longlong_as_double((long long)4607182418800017408ULL);
double v9 = __longlong_as_double((long long)4607182418800017408ULL);
double v10 = __dmul_rn(v0, v0);
double v11 = __dmul_rn(v10, v0);
double v12 = __dmul_rn(v11, v2);
double v13 = __fma_rn(v9, v12, v0);
double v14 = __dmul_rn(v13, v4);
double v15 = tanh(v14);
double v16 = __fma_rn(v7, v8, v15);
double v17 = __dmul_rn(v6, v16);
output[index] = v17;
}
)CUDA"},
    {nullptr, nullptr}};

// Buffer.gelu's pullback: x and g; kappa, beta and 3 kappa.
inline constexpr Formula gelu_bwd = {
    "gelu_bwd", 2, 3, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0, unsigned long long word1, unsigned long long word2) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
const float input3[1] = {__uint_as_float((unsigned int)word1)};
const float input4[1] = {__uint_as_float((unsigned int)word2)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
unsigned long long u4 = 0ULL;
float v5 = input3[u4];
unsigned long long u6 = 0ULL;
float v7 = input4[u6];
float v8 = __uint_as_float(1065353216U);
float v9 = __fmul_rn(v0, v0);
float v10 = __fmul_rn(v9, v0);
float v11 = __fmul_rn(v10, v3);
float v12 = __fmaf_rn(v8, v11, v0);
float v13 = __fmul_rn(v12, v5);
float v14 = __uint_as_float(1065353216U);
float v15 = __fmaf_rn(v14, v13, v13);
float v16 = fabsf(v15);
float v17 = (-v16);
float v18 = expf(v17);
float v19 = __uint_as_float(1065353216U);
float v20 = __fadd_rn(v18, v19);
float v21 = __uint_as_float(0U);
float v22 = __uint_as_float(1065353216U);
float v23 = __fmaf_rn(v22, v13, v13);
bool p24 = (v21 < v23);
float v25;
if (p24) {
float v26 = __uint_as_float(1065353216U);
float v27 = __fdiv_rn(v26, v20);
v25 = v27;
} else {
float v28 = __fdiv_rn(v18, v20);
v25 = v28;
}
float v29 = fabsf(v13);
float v30 = (-v29);
float v31 = expf(v30);
float v32 = __uint_as_float(1065353216U);
float v33 = __fmaf_rn(v32, v31, v31);
float v34 = __uint_as_float(1065353216U);
float v35 = __uint_as_float(1065353216U);
float v36 = __fmul_rn(v31, v31);
float v37 = __fmaf_rn(v34, v35, v36);
float v38 = __fdiv_rn(v33, v37);
float v39 = __fmul_rn(v38, v38);
float v40 = __uint_as_float(0U);
bool p41 = (v39 == v40);
float v42;
if (p41) {
float v43 = __uint_as_float(0U);
v42 = v43;
} else {
float v44 = __fmul_rn(v0, v39);
float v45 = __uint_as_float(1065353216U);
float v46 = __uint_as_float(1065353216U);
float v47 = __fmul_rn(v0, v7);
float v48 = __fmul_rn(v47, v0);
float v49 = __fmaf_rn(v45, v46, v48);
float v50 = __fmul_rn(v49, v5);
float v51 = __fmul_rn(v44, v50);
v42 = v51;
}
bool p52 = isnan(v1);
float v53;
if (p52) {
float v54 = __fadd_rn(v1, v1);
v53 = v54;
} else {
float v55 = __uint_as_float(1065353216U);
float v56 = __uint_as_float(1065353216U);
float v57 = __fmaf_rn(v56, v25, v25);
float v58 = __fmaf_rn(v55, v42, v57);
float v59 = __uint_as_float(1056964608U);
float v60 = __fmul_rn(v58, v59);
float v61 = __fmul_rn(v60, v1);
v53 = v61;
}
output[index] = v53;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0, unsigned long long word1, unsigned long long word2) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
const double input3[1] = {__longlong_as_double((long long)word1)};
const double input4[1] = {__longlong_as_double((long long)word2)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
unsigned long long u4 = 0ULL;
double v5 = input3[u4];
unsigned long long u6 = 0ULL;
double v7 = input4[u6];
double v8 = __longlong_as_double((long long)4607182418800017408ULL);
double v9 = __dmul_rn(v0, v0);
double v10 = __dmul_rn(v9, v0);
double v11 = __dmul_rn(v10, v3);
double v12 = __fma_rn(v8, v11, v0);
double v13 = __dmul_rn(v12, v5);
double v14 = __longlong_as_double((long long)4607182418800017408ULL);
double v15 = __fma_rn(v14, v13, v13);
double v16 = fabs(v15);
double v17 = (-v16);
double v18 = exp(v17);
double v19 = __longlong_as_double((long long)4607182418800017408ULL);
double v20 = __dadd_rn(v18, v19);
double v21 = __longlong_as_double((long long)0ULL);
double v22 = __longlong_as_double((long long)4607182418800017408ULL);
double v23 = __fma_rn(v22, v13, v13);
bool p24 = (v21 < v23);
double v25;
if (p24) {
double v26 = __longlong_as_double((long long)4607182418800017408ULL);
double v27 = __ddiv_rn(v26, v20);
v25 = v27;
} else {
double v28 = __ddiv_rn(v18, v20);
v25 = v28;
}
double v29 = fabs(v13);
double v30 = (-v29);
double v31 = exp(v30);
double v32 = __longlong_as_double((long long)4607182418800017408ULL);
double v33 = __fma_rn(v32, v31, v31);
double v34 = __longlong_as_double((long long)4607182418800017408ULL);
double v35 = __longlong_as_double((long long)4607182418800017408ULL);
double v36 = __dmul_rn(v31, v31);
double v37 = __fma_rn(v34, v35, v36);
double v38 = __ddiv_rn(v33, v37);
double v39 = __dmul_rn(v38, v38);
double v40 = __longlong_as_double((long long)0ULL);
bool p41 = (v39 == v40);
double v42;
if (p41) {
double v43 = __longlong_as_double((long long)0ULL);
v42 = v43;
} else {
double v44 = __dmul_rn(v0, v39);
double v45 = __longlong_as_double((long long)4607182418800017408ULL);
double v46 = __longlong_as_double((long long)4607182418800017408ULL);
double v47 = __dmul_rn(v0, v7);
double v48 = __dmul_rn(v47, v0);
double v49 = __fma_rn(v45, v46, v48);
double v50 = __dmul_rn(v49, v5);
double v51 = __dmul_rn(v44, v50);
v42 = v51;
}
bool p52 = isnan(v1);
double v53;
if (p52) {
double v54 = __dadd_rn(v1, v1);
v53 = v54;
} else {
double v55 = __longlong_as_double((long long)4607182418800017408ULL);
double v56 = __longlong_as_double((long long)4607182418800017408ULL);
double v57 = __fma_rn(v56, v25, v25);
double v58 = __fma_rn(v55, v42, v57);
double v59 = __longlong_as_double((long long)4602678819172646912ULL);
double v60 = __dmul_rn(v58, v59);
double v61 = __dmul_rn(v60, v1);
v53 = v61;
}
output[index] = v53;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.exp: x and g.
inline constexpr Formula exp_bwd = {
    "exp_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = expf(v0);
float v2 = input1[index];
bool p3 = isnan(v1);
float v4;
if (p3) {
float v5 = __fadd_rn(v1, v1);
v4 = v5;
} else {
float v6 = __fmul_rn(v2, v1);
v4 = v6;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = exp(v0);
double v2 = input1[index];
bool p3 = isnan(v1);
double v4;
if (p3) {
double v5 = __dadd_rn(v1, v1);
v4 = v5;
} else {
double v6 = __dmul_rn(v2, v1);
v4 = v6;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.sin: x and g.
inline constexpr Formula sin_bwd = {
    "sin_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = cosf(v0);
float v2 = input1[index];
bool p3 = isnan(v2);
float v4;
if (p3) {
float v5 = __fadd_rn(v2, v2);
v4 = v5;
} else {
float v6 = __fmul_rn(v1, v2);
v4 = v6;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = cos(v0);
double v2 = input1[index];
bool p3 = isnan(v2);
double v4;
if (p3) {
double v5 = __dadd_rn(v2, v2);
v4 = v5;
} else {
double v6 = __dmul_rn(v1, v2);
v4 = v6;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.cos: x and g.
inline constexpr Formula cos_bwd = {
    "cos_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = sinf(v0);
float v2 = __uint_as_float(3212836864U);
float v3 = __fmul_rn(v1, v2);
float v4 = input1[index];
bool p5 = isnan(v4);
float v6;
if (p5) {
float v7 = __fadd_rn(v4, v4);
v6 = v7;
} else {
float v8 = __fmul_rn(v3, v4);
v6 = v8;
}
output[index] = v6;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = sin(v0);
double v2 = __longlong_as_double((long long)13830554455654793216ULL);
double v3 = __dmul_rn(v1, v2);
double v4 = input1[index];
bool p5 = isnan(v4);
double v6;
if (p5) {
double v7 = __dadd_rn(v4, v4);
v6 = v7;
} else {
double v8 = __dmul_rn(v3, v4);
v6 = v8;
}
output[index] = v6;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.sinh: x and g.
inline constexpr Formula sinh_bwd = {
    "sinh_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = coshf(v0);
float v2 = input1[index];
bool p3 = isnan(v2);
float v4;
if (p3) {
float v5 = __fadd_rn(v2, v2);
v4 = v5;
} else {
float v6 = __fmul_rn(v1, v2);
v4 = v6;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = cosh(v0);
double v2 = input1[index];
bool p3 = isnan(v2);
double v4;
if (p3) {
double v5 = __dadd_rn(v2, v2);
v4 = v5;
} else {
double v6 = __dmul_rn(v1, v2);
v4 = v6;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.cosh: x and g.
inline constexpr Formula cosh_bwd = {
    "cosh_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = sinhf(v0);
float v2 = input1[index];
bool p3 = isnan(v2);
float v4;
if (p3) {
float v5 = __fadd_rn(v2, v2);
v4 = v5;
} else {
float v6 = __fmul_rn(v1, v2);
v4 = v6;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = sinh(v0);
double v2 = input1[index];
bool p3 = isnan(v2);
double v4;
if (p3) {
double v5 = __dadd_rn(v2, v2);
v4 = v5;
} else {
double v6 = __dmul_rn(v1, v2);
v4 = v6;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.reciprocal: x and g.
inline constexpr Formula reciprocal_bwd = {
    "reciprocal_bwd", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = (-v1);
float v3 = __fdiv_rn(v2, v0);
float v4 = __fdiv_rn(v3, v0);
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = (-v1);
double v3 = __ddiv_rn(v2, v0);
double v4 = __ddiv_rn(v3, v0);
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// a where b is zero, +0 elsewhere: a and b.
inline constexpr Formula mask_zero = {
    "mask_zero", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = __uint_as_float(0U);
bool p3 = (v1 == v2);
float v4;
if (p3) {
v4 = v0;
} else {
float v5 = __uint_as_float(0U);
v4 = v5;
}
output[index] = v4;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = __longlong_as_double((long long)0ULL);
bool p3 = (v1 == v2);
double v4;
if (p3) {
v4 = v0;
} else {
double v5 = __longlong_as_double((long long)0ULL);
v4 = v5;
}
output[index] = v4;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Buffer.erf: x and g; 2 / sqrt(pi).
inline constexpr Formula erf_bwd = {
    "erf_bwd", 2, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
float v1 = input1[index];
float v2 = __fmul_rn(v0, v0);
float v3 = (-v2);
float v4 = expf(v3);
unsigned long long u5 = 0ULL;
float v6 = input2[u5];
bool p7 = isnan(v4);
float v8;
if (p7) {
float v9 = __fadd_rn(v4, v4);
v8 = v9;
} else {
float v10 = __fmul_rn(v6, v4);
v8 = v10;
}
bool p11 = isnan(v1);
float v12;
if (p11) {
float v13 = __fadd_rn(v1, v1);
v12 = v13;
} else {
float v14 = __fmul_rn(v8, v1);
v12 = v14;
}
output[index] = v12;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
double v1 = input1[index];
double v2 = __dmul_rn(v0, v0);
double v3 = (-v2);
double v4 = exp(v3);
unsigned long long u5 = 0ULL;
double v6 = input2[u5];
bool p7 = isnan(v4);
double v8;
if (p7) {
double v9 = __dadd_rn(v4, v4);
v8 = v9;
} else {
double v10 = __dmul_rn(v6, v4);
v8 = v10;
}
bool p11 = isnan(v1);
double v12;
if (p11) {
double v13 = __dadd_rn(v1, v1);
v12 = v13;
} else {
double v14 = __dmul_rn(v8, v1);
v12 = v14;
}
output[index] = v12;
}
)CUDA"},
    {nullptr, nullptr}};

// softplus: x.
inline constexpr Formula softplus = {
    "softplus", 1, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = __uint_as_float(0U);
bool p2 = (v0 == v1);
float v3;
if (p2) {
float v4 = __uint_as_float(0U);
bool p5 = (v0 == v4);
float v6;
if (p5) {
float v7 = __uint_as_float(1065353216U);
float v8 = __uint_as_float(0U);
float v9 = __fmaf_rn(v7, v8, v0);
v6 = v9;
} else {
bool p10 = isnan(v0);
float v11;
if (p10) {
v11 = v0;
} else {
bool p12 = false;
float v13;
if (p12) {
float v14 = __uint_as_float(0U);
v13 = v14;
} else {
float v15 = __uint_as_float(0U);
bool p16 = (v0 < v15);
float v17;
if (p16) {
float v18 = __uint_as_float(0U);
v17 = v18;
} else {
float v19 = __uint_as_float(0U);
bool p20 = (v19 < v0);
float v21;
if (p20) {
v21 = v0;
} else {
bool p22 = (!isnan(v0) && signbit(v0));
float v23;
if (p22) {
float v24 = __uint_as_float(0U);
v23 = v24;
} else {
v23 = v0;
}
v21 = v23;
}
v17 = v21;
}
v13 = v17;
}
v11 = v13;
}
v6 = v11;
}
v3 = v6;
} else {
bool p25 = isnan(v0);
float v26;
if (p25) {
v26 = v0;
} else {
bool p27 = false;
float v28;
if (p27) {
float v29 = __uint_as_float(0U);
v28 = v29;
} else {
float v30 = __uint_as_float(0U);
bool p31 = (v0 < v30);
float v32;
if (p31) {
float v33 = __uint_as_float(0U);
v32 = v33;
} else {
float v34 = __uint_as_float(0U);
bool p35 = (v34 < v0);
float v36;
if (p35) {
v36 = v0;
} else {
bool p37 = (!isnan(v0) && signbit(v0));
float v38;
if (p37) {
float v39 = __uint_as_float(0U);
v38 = v39;
} else {
v38 = v0;
}
v36 = v38;
}
v32 = v36;
}
v28 = v32;
}
v26 = v28;
}
v3 = v26;
}
float v40 = __uint_as_float(1065353216U);
float v41 = fabsf(v0);
float v42 = __uint_as_float(3212836864U);
float v43 = __fmul_rn(v41, v42);
float v44 = expf(v43);
float v45 = log1pf(v44);
float v46 = __fmaf_rn(v40, v45, v3);
output[index] = v46;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = __longlong_as_double((long long)0ULL);
bool p2 = (v0 == v1);
double v3;
if (p2) {
double v4 = __longlong_as_double((long long)0ULL);
bool p5 = (v0 == v4);
double v6;
if (p5) {
double v7 = __longlong_as_double((long long)4607182418800017408ULL);
double v8 = __longlong_as_double((long long)0ULL);
double v9 = __fma_rn(v7, v8, v0);
v6 = v9;
} else {
bool p10 = isnan(v0);
double v11;
if (p10) {
v11 = v0;
} else {
bool p12 = false;
double v13;
if (p12) {
double v14 = __longlong_as_double((long long)0ULL);
v13 = v14;
} else {
double v15 = __longlong_as_double((long long)0ULL);
bool p16 = (v0 < v15);
double v17;
if (p16) {
double v18 = __longlong_as_double((long long)0ULL);
v17 = v18;
} else {
double v19 = __longlong_as_double((long long)0ULL);
bool p20 = (v19 < v0);
double v21;
if (p20) {
v21 = v0;
} else {
bool p22 = (!isnan(v0) && signbit(v0));
double v23;
if (p22) {
double v24 = __longlong_as_double((long long)0ULL);
v23 = v24;
} else {
v23 = v0;
}
v21 = v23;
}
v17 = v21;
}
v13 = v17;
}
v11 = v13;
}
v6 = v11;
}
v3 = v6;
} else {
bool p25 = isnan(v0);
double v26;
if (p25) {
v26 = v0;
} else {
bool p27 = false;
double v28;
if (p27) {
double v29 = __longlong_as_double((long long)0ULL);
v28 = v29;
} else {
double v30 = __longlong_as_double((long long)0ULL);
bool p31 = (v0 < v30);
double v32;
if (p31) {
double v33 = __longlong_as_double((long long)0ULL);
v32 = v33;
} else {
double v34 = __longlong_as_double((long long)0ULL);
bool p35 = (v34 < v0);
double v36;
if (p35) {
v36 = v0;
} else {
bool p37 = (!isnan(v0) && signbit(v0));
double v38;
if (p37) {
double v39 = __longlong_as_double((long long)0ULL);
v38 = v39;
} else {
v38 = v0;
}
v36 = v38;
}
v32 = v36;
}
v28 = v32;
}
v26 = v28;
}
v3 = v26;
}
double v40 = __longlong_as_double((long long)4607182418800017408ULL);
double v41 = fabs(v0);
double v42 = __longlong_as_double((long long)13830554455654793216ULL);
double v43 = __dmul_rn(v41, v42);
double v44 = exp(v43);
double v45 = log1p(v44);
double v46 = __fma_rn(v40, v45, v3);
output[index] = v46;
}
)CUDA"},
    {nullptr, nullptr}};

// Op.softplus .smooth: x; beta.
inline constexpr Formula softplus_smooth = {
    "softplus_smooth", 1, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
unsigned long long u1 = 0ULL;
float v2 = input1[u1];
float v3 = __fmul_rn(v0, v2);
float v4 = fabsf(v3);
float v5 = (-v4);
float v6 = expf(v5);
float v7 = log1pf(v6);
float v8 = __fdiv_rn(v7, v2);
float v9 = __uint_as_float(0U);
bool p10 = (v9 < v3);
float v11;
if (p10) {
float v12 = __uint_as_float(1065353216U);
float v13 = __fmaf_rn(v12, v8, v0);
v11 = v13;
} else {
v11 = v8;
}
output[index] = v11;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
unsigned long long u1 = 0ULL;
double v2 = input1[u1];
double v3 = __dmul_rn(v0, v2);
double v4 = fabs(v3);
double v5 = (-v4);
double v6 = exp(v5);
double v7 = log1p(v6);
double v8 = __ddiv_rn(v7, v2);
double v9 = __longlong_as_double((long long)0ULL);
bool p10 = (v9 < v3);
double v11;
if (p10) {
double v12 = __longlong_as_double((long long)4607182418800017408ULL);
double v13 = __fma_rn(v12, v8, v0);
v11 = v13;
} else {
v11 = v8;
}
output[index] = v11;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of Op.softplus .smooth: x and g; beta.
inline constexpr Formula softplus_smooth_bwd = {
    "softplus_smooth_bwd", 2, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
float v4 = __fmul_rn(v0, v3);
float v5 = fabsf(v4);
float v6 = (-v5);
float v7 = expf(v6);
float v8 = __uint_as_float(1065353216U);
float v9 = __fadd_rn(v7, v8);
float v10 = __uint_as_float(0U);
float v11 = __fmul_rn(v0, v3);
bool p12 = (v10 < v11);
float v13;
if (p12) {
float v14 = __uint_as_float(1065353216U);
float v15 = __fdiv_rn(v14, v9);
v13 = v15;
} else {
float v16 = __fdiv_rn(v7, v9);
v13 = v16;
}
bool p17 = isnan(v13);
float v18;
if (p17) {
float v19 = __fadd_rn(v13, v13);
v18 = v19;
} else {
float v20 = __fmul_rn(v1, v13);
v18 = v20;
}
output[index] = v18;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
double v4 = __dmul_rn(v0, v3);
double v5 = fabs(v4);
double v6 = (-v5);
double v7 = exp(v6);
double v8 = __longlong_as_double((long long)4607182418800017408ULL);
double v9 = __dadd_rn(v7, v8);
double v10 = __longlong_as_double((long long)0ULL);
double v11 = __dmul_rn(v0, v3);
bool p12 = (v10 < v11);
double v13;
if (p12) {
double v14 = __longlong_as_double((long long)4607182418800017408ULL);
double v15 = __ddiv_rn(v14, v9);
v13 = v15;
} else {
double v16 = __ddiv_rn(v7, v9);
v13 = v16;
}
bool p17 = isnan(v13);
double v18;
if (p17) {
double v19 = __dadd_rn(v13, v13);
v18 = v19;
} else {
double v20 = __dmul_rn(v1, v13);
v18 = v20;
}
output[index] = v18;
}
)CUDA"},
    {nullptr, nullptr}};

// the binary cross-entropy of logits: x and y.
inline constexpr Formula bce_logits = {
    "bce_logits", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = __uint_as_float(3212836864U);
float v3 = __uint_as_float(1065353216U);
float v4 = __fmaf_rn(v2, v1, v3);
float v5 = (-v0);
float v6 = __uint_as_float(0U);
bool p7 = (v5 == v6);
float v8;
if (p7) {
float v9 = (-v0);
float v10 = __uint_as_float(0U);
bool p11 = (v9 == v10);
float v12;
if (p11) {
float v13 = __uint_as_float(1065353216U);
float v14 = __uint_as_float(0U);
float v15 = (-v0);
float v16 = __fmaf_rn(v13, v14, v15);
v12 = v16;
} else {
float v17 = (-v0);
bool p18 = isnan(v17);
float v19;
if (p18) {
float v20 = (-v0);
v19 = v20;
} else {
bool p21 = false;
float v22;
if (p21) {
float v23 = __uint_as_float(0U);
v22 = v23;
} else {
float v24 = (-v0);
float v25 = __uint_as_float(0U);
bool p26 = (v24 < v25);
float v27;
if (p26) {
float v28 = __uint_as_float(0U);
v27 = v28;
} else {
float v29 = __uint_as_float(0U);
float v30 = (-v0);
bool p31 = (v29 < v30);
float v32;
if (p31) {
float v33 = (-v0);
v32 = v33;
} else {
float v34 = (-v0);
bool p35 = (!isnan(v34) && signbit(v34));
float v36;
if (p35) {
float v37 = __uint_as_float(0U);
v36 = v37;
} else {
float v38 = (-v0);
v36 = v38;
}
v32 = v36;
}
v27 = v32;
}
v22 = v27;
}
v19 = v22;
}
v12 = v19;
}
v8 = v12;
} else {
float v39 = (-v0);
bool p40 = isnan(v39);
float v41;
if (p40) {
float v42 = (-v0);
v41 = v42;
} else {
bool p43 = false;
float v44;
if (p43) {
float v45 = __uint_as_float(0U);
v44 = v45;
} else {
float v46 = (-v0);
float v47 = __uint_as_float(0U);
bool p48 = (v46 < v47);
float v49;
if (p48) {
float v50 = __uint_as_float(0U);
v49 = v50;
} else {
float v51 = __uint_as_float(0U);
float v52 = (-v0);
bool p53 = (v51 < v52);
float v54;
if (p53) {
float v55 = (-v0);
v54 = v55;
} else {
float v56 = (-v0);
bool p57 = (!isnan(v56) && signbit(v56));
float v58;
if (p57) {
float v59 = __uint_as_float(0U);
v58 = v59;
} else {
float v60 = (-v0);
v58 = v60;
}
v54 = v58;
}
v49 = v54;
}
v44 = v49;
}
v41 = v44;
}
v8 = v41;
}
float v61 = __uint_as_float(1065353216U);
float v62 = (-v0);
float v63 = fabsf(v62);
float v64 = __uint_as_float(3212836864U);
float v65 = __fmul_rn(v63, v64);
float v66 = expf(v65);
float v67 = log1pf(v66);
float v68 = __fmaf_rn(v61, v67, v8);
bool p69 = isnan(v68);
float v70;
if (p69) {
float v71 = __fadd_rn(v68, v68);
v70 = v71;
} else {
float v72 = __fmul_rn(v1, v68);
v70 = v72;
}
float v73 = __uint_as_float(0U);
bool p74 = (v0 == v73);
float v75;
if (p74) {
float v76 = __uint_as_float(0U);
bool p77 = (v0 == v76);
float v78;
if (p77) {
float v79 = __uint_as_float(1065353216U);
float v80 = __uint_as_float(0U);
float v81 = __fmaf_rn(v79, v80, v0);
v78 = v81;
} else {
bool p82 = isnan(v0);
float v83;
if (p82) {
v83 = v0;
} else {
bool p84 = false;
float v85;
if (p84) {
float v86 = __uint_as_float(0U);
v85 = v86;
} else {
float v87 = __uint_as_float(0U);
bool p88 = (v0 < v87);
float v89;
if (p88) {
float v90 = __uint_as_float(0U);
v89 = v90;
} else {
float v91 = __uint_as_float(0U);
bool p92 = (v91 < v0);
float v93;
if (p92) {
v93 = v0;
} else {
bool p94 = (!isnan(v0) && signbit(v0));
float v95;
if (p94) {
float v96 = __uint_as_float(0U);
v95 = v96;
} else {
v95 = v0;
}
v93 = v95;
}
v89 = v93;
}
v85 = v89;
}
v83 = v85;
}
v78 = v83;
}
v75 = v78;
} else {
bool p97 = isnan(v0);
float v98;
if (p97) {
v98 = v0;
} else {
bool p99 = false;
float v100;
if (p99) {
float v101 = __uint_as_float(0U);
v100 = v101;
} else {
float v102 = __uint_as_float(0U);
bool p103 = (v0 < v102);
float v104;
if (p103) {
float v105 = __uint_as_float(0U);
v104 = v105;
} else {
float v106 = __uint_as_float(0U);
bool p107 = (v106 < v0);
float v108;
if (p107) {
v108 = v0;
} else {
bool p109 = (!isnan(v0) && signbit(v0));
float v110;
if (p109) {
float v111 = __uint_as_float(0U);
v110 = v111;
} else {
v110 = v0;
}
v108 = v110;
}
v104 = v108;
}
v100 = v104;
}
v98 = v100;
}
v75 = v98;
}
float v112 = __uint_as_float(1065353216U);
float v113 = fabsf(v0);
float v114 = __uint_as_float(3212836864U);
float v115 = __fmul_rn(v113, v114);
float v116 = expf(v115);
float v117 = log1pf(v116);
float v118 = __fmaf_rn(v112, v117, v75);
bool p119 = isnan(v118);
float v120;
if (p119) {
float v121 = __fadd_rn(v118, v118);
v120 = v121;
} else {
float v122 = __fmul_rn(v4, v118);
v120 = v122;
}
float v123 = __uint_as_float(0U);
bool p124 = (v1 == v123);
float v125;
if (p124) {
float v126 = __uint_as_float(0U);
v125 = v126;
} else {
v125 = v70;
}
float v127 = __uint_as_float(0U);
bool p128 = (v4 == v127);
float v129;
if (p128) {
float v130 = __uint_as_float(0U);
v129 = v130;
} else {
v129 = v120;
}
float v131 = __uint_as_float(1065353216U);
float v132 = __fmaf_rn(v131, v129, v125);
output[index] = v132;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = __longlong_as_double((long long)13830554455654793216ULL);
double v3 = __longlong_as_double((long long)4607182418800017408ULL);
double v4 = __fma_rn(v2, v1, v3);
double v5 = (-v0);
double v6 = __longlong_as_double((long long)0ULL);
bool p7 = (v5 == v6);
double v8;
if (p7) {
double v9 = (-v0);
double v10 = __longlong_as_double((long long)0ULL);
bool p11 = (v9 == v10);
double v12;
if (p11) {
double v13 = __longlong_as_double((long long)4607182418800017408ULL);
double v14 = __longlong_as_double((long long)0ULL);
double v15 = (-v0);
double v16 = __fma_rn(v13, v14, v15);
v12 = v16;
} else {
double v17 = (-v0);
bool p18 = isnan(v17);
double v19;
if (p18) {
double v20 = (-v0);
v19 = v20;
} else {
bool p21 = false;
double v22;
if (p21) {
double v23 = __longlong_as_double((long long)0ULL);
v22 = v23;
} else {
double v24 = (-v0);
double v25 = __longlong_as_double((long long)0ULL);
bool p26 = (v24 < v25);
double v27;
if (p26) {
double v28 = __longlong_as_double((long long)0ULL);
v27 = v28;
} else {
double v29 = __longlong_as_double((long long)0ULL);
double v30 = (-v0);
bool p31 = (v29 < v30);
double v32;
if (p31) {
double v33 = (-v0);
v32 = v33;
} else {
double v34 = (-v0);
bool p35 = (!isnan(v34) && signbit(v34));
double v36;
if (p35) {
double v37 = __longlong_as_double((long long)0ULL);
v36 = v37;
} else {
double v38 = (-v0);
v36 = v38;
}
v32 = v36;
}
v27 = v32;
}
v22 = v27;
}
v19 = v22;
}
v12 = v19;
}
v8 = v12;
} else {
double v39 = (-v0);
bool p40 = isnan(v39);
double v41;
if (p40) {
double v42 = (-v0);
v41 = v42;
} else {
bool p43 = false;
double v44;
if (p43) {
double v45 = __longlong_as_double((long long)0ULL);
v44 = v45;
} else {
double v46 = (-v0);
double v47 = __longlong_as_double((long long)0ULL);
bool p48 = (v46 < v47);
double v49;
if (p48) {
double v50 = __longlong_as_double((long long)0ULL);
v49 = v50;
} else {
double v51 = __longlong_as_double((long long)0ULL);
double v52 = (-v0);
bool p53 = (v51 < v52);
double v54;
if (p53) {
double v55 = (-v0);
v54 = v55;
} else {
double v56 = (-v0);
bool p57 = (!isnan(v56) && signbit(v56));
double v58;
if (p57) {
double v59 = __longlong_as_double((long long)0ULL);
v58 = v59;
} else {
double v60 = (-v0);
v58 = v60;
}
v54 = v58;
}
v49 = v54;
}
v44 = v49;
}
v41 = v44;
}
v8 = v41;
}
double v61 = __longlong_as_double((long long)4607182418800017408ULL);
double v62 = (-v0);
double v63 = fabs(v62);
double v64 = __longlong_as_double((long long)13830554455654793216ULL);
double v65 = __dmul_rn(v63, v64);
double v66 = exp(v65);
double v67 = log1p(v66);
double v68 = __fma_rn(v61, v67, v8);
bool p69 = isnan(v68);
double v70;
if (p69) {
double v71 = __dadd_rn(v68, v68);
v70 = v71;
} else {
double v72 = __dmul_rn(v1, v68);
v70 = v72;
}
double v73 = __longlong_as_double((long long)0ULL);
bool p74 = (v0 == v73);
double v75;
if (p74) {
double v76 = __longlong_as_double((long long)0ULL);
bool p77 = (v0 == v76);
double v78;
if (p77) {
double v79 = __longlong_as_double((long long)4607182418800017408ULL);
double v80 = __longlong_as_double((long long)0ULL);
double v81 = __fma_rn(v79, v80, v0);
v78 = v81;
} else {
bool p82 = isnan(v0);
double v83;
if (p82) {
v83 = v0;
} else {
bool p84 = false;
double v85;
if (p84) {
double v86 = __longlong_as_double((long long)0ULL);
v85 = v86;
} else {
double v87 = __longlong_as_double((long long)0ULL);
bool p88 = (v0 < v87);
double v89;
if (p88) {
double v90 = __longlong_as_double((long long)0ULL);
v89 = v90;
} else {
double v91 = __longlong_as_double((long long)0ULL);
bool p92 = (v91 < v0);
double v93;
if (p92) {
v93 = v0;
} else {
bool p94 = (!isnan(v0) && signbit(v0));
double v95;
if (p94) {
double v96 = __longlong_as_double((long long)0ULL);
v95 = v96;
} else {
v95 = v0;
}
v93 = v95;
}
v89 = v93;
}
v85 = v89;
}
v83 = v85;
}
v78 = v83;
}
v75 = v78;
} else {
bool p97 = isnan(v0);
double v98;
if (p97) {
v98 = v0;
} else {
bool p99 = false;
double v100;
if (p99) {
double v101 = __longlong_as_double((long long)0ULL);
v100 = v101;
} else {
double v102 = __longlong_as_double((long long)0ULL);
bool p103 = (v0 < v102);
double v104;
if (p103) {
double v105 = __longlong_as_double((long long)0ULL);
v104 = v105;
} else {
double v106 = __longlong_as_double((long long)0ULL);
bool p107 = (v106 < v0);
double v108;
if (p107) {
v108 = v0;
} else {
bool p109 = (!isnan(v0) && signbit(v0));
double v110;
if (p109) {
double v111 = __longlong_as_double((long long)0ULL);
v110 = v111;
} else {
v110 = v0;
}
v108 = v110;
}
v104 = v108;
}
v100 = v104;
}
v98 = v100;
}
v75 = v98;
}
double v112 = __longlong_as_double((long long)4607182418800017408ULL);
double v113 = fabs(v0);
double v114 = __longlong_as_double((long long)13830554455654793216ULL);
double v115 = __dmul_rn(v113, v114);
double v116 = exp(v115);
double v117 = log1p(v116);
double v118 = __fma_rn(v112, v117, v75);
bool p119 = isnan(v118);
double v120;
if (p119) {
double v121 = __dadd_rn(v118, v118);
v120 = v121;
} else {
double v122 = __dmul_rn(v4, v118);
v120 = v122;
}
double v123 = __longlong_as_double((long long)0ULL);
bool p124 = (v1 == v123);
double v125;
if (p124) {
double v126 = __longlong_as_double((long long)0ULL);
v125 = v126;
} else {
v125 = v70;
}
double v127 = __longlong_as_double((long long)0ULL);
bool p128 = (v4 == v127);
double v129;
if (p128) {
double v130 = __longlong_as_double((long long)0ULL);
v129 = v130;
} else {
v129 = v120;
}
double v131 = __longlong_as_double((long long)4607182418800017408ULL);
double v132 = __fma_rn(v131, v129, v125);
output[index] = v132;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of the binary cross-entropy of logits to x: x, y and g.
inline constexpr Formula bce_logits_bwd = {
    "bce_logits_bwd", 3, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, const float* input2, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = input2[index];
float v3 = fabsf(v0);
float v4 = (-v3);
float v5 = expf(v4);
float v6 = __uint_as_float(1065353216U);
float v7 = __fadd_rn(v5, v6);
float v8 = __uint_as_float(0U);
bool p9 = (v8 < v0);
float v10;
if (p9) {
float v11 = __uint_as_float(1065353216U);
float v12 = __fdiv_rn(v11, v7);
v10 = v12;
} else {
float v13 = __fdiv_rn(v5, v7);
v10 = v13;
}
bool p14 = isnan(v10);
float v15;
if (p14) {
float v16 = __fadd_rn(v10, v10);
v15 = v16;
} else {
float v17 = __uint_as_float(3212836864U);
float v18 = __uint_as_float(1065353216U);
float v19 = __fmaf_rn(v17, v1, v18);
float v20 = __fmul_rn(v19, v10);
v15 = v20;
}
float v21 = (-v0);
float v22 = fabsf(v21);
float v23 = (-v22);
float v24 = expf(v23);
float v25 = __uint_as_float(1065353216U);
float v26 = __fadd_rn(v24, v25);
float v27 = __uint_as_float(0U);
float v28 = (-v0);
bool p29 = (v27 < v28);
float v30;
if (p29) {
float v31 = __uint_as_float(1065353216U);
float v32 = __fdiv_rn(v31, v26);
v30 = v32;
} else {
float v33 = __fdiv_rn(v24, v26);
v30 = v33;
}
bool p34 = isnan(v30);
float v35;
if (p34) {
float v36 = __fadd_rn(v30, v30);
v35 = v36;
} else {
float v37 = __fmul_rn(v1, v30);
v35 = v37;
}
bool p38 = isnan(v2);
float v39;
if (p38) {
float v40 = __fadd_rn(v2, v2);
v39 = v40;
} else {
float v41 = __uint_as_float(3212836864U);
float v42 = __fmaf_rn(v41, v35, v15);
float v43 = __fmul_rn(v42, v2);
v39 = v43;
}
output[index] = v39;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, const double* input2, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = input2[index];
double v3 = fabs(v0);
double v4 = (-v3);
double v5 = exp(v4);
double v6 = __longlong_as_double((long long)4607182418800017408ULL);
double v7 = __dadd_rn(v5, v6);
double v8 = __longlong_as_double((long long)0ULL);
bool p9 = (v8 < v0);
double v10;
if (p9) {
double v11 = __longlong_as_double((long long)4607182418800017408ULL);
double v12 = __ddiv_rn(v11, v7);
v10 = v12;
} else {
double v13 = __ddiv_rn(v5, v7);
v10 = v13;
}
bool p14 = isnan(v10);
double v15;
if (p14) {
double v16 = __dadd_rn(v10, v10);
v15 = v16;
} else {
double v17 = __longlong_as_double((long long)13830554455654793216ULL);
double v18 = __longlong_as_double((long long)4607182418800017408ULL);
double v19 = __fma_rn(v17, v1, v18);
double v20 = __dmul_rn(v19, v10);
v15 = v20;
}
double v21 = (-v0);
double v22 = fabs(v21);
double v23 = (-v22);
double v24 = exp(v23);
double v25 = __longlong_as_double((long long)4607182418800017408ULL);
double v26 = __dadd_rn(v24, v25);
double v27 = __longlong_as_double((long long)0ULL);
double v28 = (-v0);
bool p29 = (v27 < v28);
double v30;
if (p29) {
double v31 = __longlong_as_double((long long)4607182418800017408ULL);
double v32 = __ddiv_rn(v31, v26);
v30 = v32;
} else {
double v33 = __ddiv_rn(v24, v26);
v30 = v33;
}
bool p34 = isnan(v30);
double v35;
if (p34) {
double v36 = __dadd_rn(v30, v30);
v35 = v36;
} else {
double v37 = __dmul_rn(v1, v30);
v35 = v37;
}
bool p38 = isnan(v2);
double v39;
if (p38) {
double v40 = __dadd_rn(v2, v2);
v39 = v40;
} else {
double v41 = __longlong_as_double((long long)13830554455654793216ULL);
double v42 = __fma_rn(v41, v35, v15);
double v43 = __dmul_rn(v42, v2);
v39 = v43;
}
output[index] = v39;
}
)CUDA"},
    {nullptr, nullptr}};

// -(x * g): x and g.
inline constexpr Formula neg_product = {
    "neg_product", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
bool p2 = isnan(v1);
float v3;
if (p2) {
float v4 = __fadd_rn(v1, v1);
v3 = v4;
} else {
float v5 = __fmul_rn(v0, v1);
v3 = v5;
}
float v6 = (-v3);
output[index] = v6;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
bool p2 = isnan(v1);
double v3;
if (p2) {
double v4 = __dadd_rn(v1, v1);
v3 = v4;
} else {
double v5 = __dmul_rn(v0, v1);
v3 = v5;
}
double v6 = (-v3);
output[index] = v6;
}
)CUDA"},
    {nullptr, nullptr}};

// log (softplus x + epsilon): x; epsilon.
inline constexpr Formula safe_log = {
    "safe_log", 1, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
unsigned long long u1 = 0ULL;
float v2 = input1[u1];
float v3 = __uint_as_float(0U);
bool p4 = (v0 == v3);
float v5;
if (p4) {
float v6 = __uint_as_float(0U);
bool p7 = (v0 == v6);
float v8;
if (p7) {
float v9 = __uint_as_float(1065353216U);
float v10 = __uint_as_float(0U);
float v11 = __fmaf_rn(v9, v10, v0);
v8 = v11;
} else {
bool p12 = isnan(v0);
float v13;
if (p12) {
v13 = v0;
} else {
bool p14 = false;
float v15;
if (p14) {
float v16 = __uint_as_float(0U);
v15 = v16;
} else {
float v17 = __uint_as_float(0U);
bool p18 = (v0 < v17);
float v19;
if (p18) {
float v20 = __uint_as_float(0U);
v19 = v20;
} else {
float v21 = __uint_as_float(0U);
bool p22 = (v21 < v0);
float v23;
if (p22) {
v23 = v0;
} else {
bool p24 = (!isnan(v0) && signbit(v0));
float v25;
if (p24) {
float v26 = __uint_as_float(0U);
v25 = v26;
} else {
v25 = v0;
}
v23 = v25;
}
v19 = v23;
}
v15 = v19;
}
v13 = v15;
}
v8 = v13;
}
v5 = v8;
} else {
bool p27 = isnan(v0);
float v28;
if (p27) {
v28 = v0;
} else {
bool p29 = false;
float v30;
if (p29) {
float v31 = __uint_as_float(0U);
v30 = v31;
} else {
float v32 = __uint_as_float(0U);
bool p33 = (v0 < v32);
float v34;
if (p33) {
float v35 = __uint_as_float(0U);
v34 = v35;
} else {
float v36 = __uint_as_float(0U);
bool p37 = (v36 < v0);
float v38;
if (p37) {
v38 = v0;
} else {
bool p39 = (!isnan(v0) && signbit(v0));
float v40;
if (p39) {
float v41 = __uint_as_float(0U);
v40 = v41;
} else {
v40 = v0;
}
v38 = v40;
}
v34 = v38;
}
v30 = v34;
}
v28 = v30;
}
v5 = v28;
}
float v42 = __uint_as_float(1065353216U);
float v43 = fabsf(v0);
float v44 = __uint_as_float(3212836864U);
float v45 = __fmul_rn(v43, v44);
float v46 = expf(v45);
float v47 = log1pf(v46);
float v48 = __fmaf_rn(v42, v47, v5);
float v49 = __uint_as_float(1065353216U);
float v50 = __fmaf_rn(v49, v2, v48);
float v51 = logf(v50);
output[index] = v51;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
unsigned long long u1 = 0ULL;
double v2 = input1[u1];
double v3 = __longlong_as_double((long long)0ULL);
bool p4 = (v0 == v3);
double v5;
if (p4) {
double v6 = __longlong_as_double((long long)0ULL);
bool p7 = (v0 == v6);
double v8;
if (p7) {
double v9 = __longlong_as_double((long long)4607182418800017408ULL);
double v10 = __longlong_as_double((long long)0ULL);
double v11 = __fma_rn(v9, v10, v0);
v8 = v11;
} else {
bool p12 = isnan(v0);
double v13;
if (p12) {
v13 = v0;
} else {
bool p14 = false;
double v15;
if (p14) {
double v16 = __longlong_as_double((long long)0ULL);
v15 = v16;
} else {
double v17 = __longlong_as_double((long long)0ULL);
bool p18 = (v0 < v17);
double v19;
if (p18) {
double v20 = __longlong_as_double((long long)0ULL);
v19 = v20;
} else {
double v21 = __longlong_as_double((long long)0ULL);
bool p22 = (v21 < v0);
double v23;
if (p22) {
v23 = v0;
} else {
bool p24 = (!isnan(v0) && signbit(v0));
double v25;
if (p24) {
double v26 = __longlong_as_double((long long)0ULL);
v25 = v26;
} else {
v25 = v0;
}
v23 = v25;
}
v19 = v23;
}
v15 = v19;
}
v13 = v15;
}
v8 = v13;
}
v5 = v8;
} else {
bool p27 = isnan(v0);
double v28;
if (p27) {
v28 = v0;
} else {
bool p29 = false;
double v30;
if (p29) {
double v31 = __longlong_as_double((long long)0ULL);
v30 = v31;
} else {
double v32 = __longlong_as_double((long long)0ULL);
bool p33 = (v0 < v32);
double v34;
if (p33) {
double v35 = __longlong_as_double((long long)0ULL);
v34 = v35;
} else {
double v36 = __longlong_as_double((long long)0ULL);
bool p37 = (v36 < v0);
double v38;
if (p37) {
v38 = v0;
} else {
bool p39 = (!isnan(v0) && signbit(v0));
double v40;
if (p39) {
double v41 = __longlong_as_double((long long)0ULL);
v40 = v41;
} else {
v40 = v0;
}
v38 = v40;
}
v34 = v38;
}
v30 = v34;
}
v28 = v30;
}
v5 = v28;
}
double v42 = __longlong_as_double((long long)4607182418800017408ULL);
double v43 = fabs(v0);
double v44 = __longlong_as_double((long long)13830554455654793216ULL);
double v45 = __dmul_rn(v43, v44);
double v46 = exp(v45);
double v47 = log1p(v46);
double v48 = __fma_rn(v42, v47, v5);
double v49 = __longlong_as_double((long long)4607182418800017408ULL);
double v50 = __fma_rn(v49, v2, v48);
double v51 = log(v50);
output[index] = v51;
}
)CUDA"},
    {nullptr, nullptr}};

// the pullback of log (softplus x + epsilon): x and g; epsilon.
inline constexpr Formula safe_log_bwd = {
    "safe_log_bwd", 2, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input2[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
float v1 = input1[index];
unsigned long long u2 = 0ULL;
float v3 = input2[u2];
float v4 = __uint_as_float(0U);
bool p5 = (v0 == v4);
float v6;
if (p5) {
float v7 = __uint_as_float(0U);
bool p8 = (v0 == v7);
float v9;
if (p8) {
float v10 = __uint_as_float(1065353216U);
float v11 = __uint_as_float(0U);
float v12 = __fmaf_rn(v10, v11, v0);
v9 = v12;
} else {
bool p13 = isnan(v0);
float v14;
if (p13) {
v14 = v0;
} else {
bool p15 = false;
float v16;
if (p15) {
float v17 = __uint_as_float(0U);
v16 = v17;
} else {
float v18 = __uint_as_float(0U);
bool p19 = (v0 < v18);
float v20;
if (p19) {
float v21 = __uint_as_float(0U);
v20 = v21;
} else {
float v22 = __uint_as_float(0U);
bool p23 = (v22 < v0);
float v24;
if (p23) {
v24 = v0;
} else {
bool p25 = (!isnan(v0) && signbit(v0));
float v26;
if (p25) {
float v27 = __uint_as_float(0U);
v26 = v27;
} else {
v26 = v0;
}
v24 = v26;
}
v20 = v24;
}
v16 = v20;
}
v14 = v16;
}
v9 = v14;
}
v6 = v9;
} else {
bool p28 = isnan(v0);
float v29;
if (p28) {
v29 = v0;
} else {
bool p30 = false;
float v31;
if (p30) {
float v32 = __uint_as_float(0U);
v31 = v32;
} else {
float v33 = __uint_as_float(0U);
bool p34 = (v0 < v33);
float v35;
if (p34) {
float v36 = __uint_as_float(0U);
v35 = v36;
} else {
float v37 = __uint_as_float(0U);
bool p38 = (v37 < v0);
float v39;
if (p38) {
v39 = v0;
} else {
bool p40 = (!isnan(v0) && signbit(v0));
float v41;
if (p40) {
float v42 = __uint_as_float(0U);
v41 = v42;
} else {
v41 = v0;
}
v39 = v41;
}
v35 = v39;
}
v31 = v35;
}
v29 = v31;
}
v6 = v29;
}
float v43 = __uint_as_float(1065353216U);
float v44 = fabsf(v0);
float v45 = __uint_as_float(3212836864U);
float v46 = __fmul_rn(v44, v45);
float v47 = expf(v46);
float v48 = log1pf(v47);
float v49 = __fmaf_rn(v43, v48, v6);
float v50 = __uint_as_float(1065353216U);
float v51 = __fmaf_rn(v50, v3, v49);
float v52 = fabsf(v0);
float v53 = (-v52);
float v54 = expf(v53);
float v55 = __uint_as_float(1065353216U);
float v56 = __fadd_rn(v54, v55);
float v57 = __uint_as_float(0U);
bool p58 = (v57 < v0);
float v59;
if (p58) {
float v60 = __uint_as_float(1065353216U);
float v61 = __fdiv_rn(v60, v56);
v59 = v61;
} else {
float v62 = __fdiv_rn(v54, v56);
v59 = v62;
}
float v63 = __fdiv_rn(v59, v51);
bool p64 = isnan(v63);
float v65;
if (p64) {
float v66 = __fdiv_rn(v59, v51);
float v67 = __fdiv_rn(v59, v51);
float v68 = __fadd_rn(v66, v67);
v65 = v68;
} else {
float v69 = __fdiv_rn(v59, v51);
float v70 = __fmul_rn(v1, v69);
v65 = v70;
}
output[index] = v65;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input2[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
double v1 = input1[index];
unsigned long long u2 = 0ULL;
double v3 = input2[u2];
double v4 = __longlong_as_double((long long)0ULL);
bool p5 = (v0 == v4);
double v6;
if (p5) {
double v7 = __longlong_as_double((long long)0ULL);
bool p8 = (v0 == v7);
double v9;
if (p8) {
double v10 = __longlong_as_double((long long)4607182418800017408ULL);
double v11 = __longlong_as_double((long long)0ULL);
double v12 = __fma_rn(v10, v11, v0);
v9 = v12;
} else {
bool p13 = isnan(v0);
double v14;
if (p13) {
v14 = v0;
} else {
bool p15 = false;
double v16;
if (p15) {
double v17 = __longlong_as_double((long long)0ULL);
v16 = v17;
} else {
double v18 = __longlong_as_double((long long)0ULL);
bool p19 = (v0 < v18);
double v20;
if (p19) {
double v21 = __longlong_as_double((long long)0ULL);
v20 = v21;
} else {
double v22 = __longlong_as_double((long long)0ULL);
bool p23 = (v22 < v0);
double v24;
if (p23) {
v24 = v0;
} else {
bool p25 = (!isnan(v0) && signbit(v0));
double v26;
if (p25) {
double v27 = __longlong_as_double((long long)0ULL);
v26 = v27;
} else {
v26 = v0;
}
v24 = v26;
}
v20 = v24;
}
v16 = v20;
}
v14 = v16;
}
v9 = v14;
}
v6 = v9;
} else {
bool p28 = isnan(v0);
double v29;
if (p28) {
v29 = v0;
} else {
bool p30 = false;
double v31;
if (p30) {
double v32 = __longlong_as_double((long long)0ULL);
v31 = v32;
} else {
double v33 = __longlong_as_double((long long)0ULL);
bool p34 = (v0 < v33);
double v35;
if (p34) {
double v36 = __longlong_as_double((long long)0ULL);
v35 = v36;
} else {
double v37 = __longlong_as_double((long long)0ULL);
bool p38 = (v37 < v0);
double v39;
if (p38) {
v39 = v0;
} else {
bool p40 = (!isnan(v0) && signbit(v0));
double v41;
if (p40) {
double v42 = __longlong_as_double((long long)0ULL);
v41 = v42;
} else {
v41 = v0;
}
v39 = v41;
}
v35 = v39;
}
v31 = v35;
}
v29 = v31;
}
v6 = v29;
}
double v43 = __longlong_as_double((long long)4607182418800017408ULL);
double v44 = fabs(v0);
double v45 = __longlong_as_double((long long)13830554455654793216ULL);
double v46 = __dmul_rn(v44, v45);
double v47 = exp(v46);
double v48 = log1p(v47);
double v49 = __fma_rn(v43, v48, v6);
double v50 = __longlong_as_double((long long)4607182418800017408ULL);
double v51 = __fma_rn(v50, v3, v49);
double v52 = fabs(v0);
double v53 = (-v52);
double v54 = exp(v53);
double v55 = __longlong_as_double((long long)4607182418800017408ULL);
double v56 = __dadd_rn(v54, v55);
double v57 = __longlong_as_double((long long)0ULL);
bool p58 = (v57 < v0);
double v59;
if (p58) {
double v60 = __longlong_as_double((long long)4607182418800017408ULL);
double v61 = __ddiv_rn(v60, v56);
v59 = v61;
} else {
double v62 = __ddiv_rn(v54, v56);
v59 = v62;
}
double v63 = __ddiv_rn(v59, v51);
bool p64 = isnan(v63);
double v65;
if (p64) {
double v66 = __ddiv_rn(v59, v51);
double v67 = __ddiv_rn(v59, v51);
double v68 = __dadd_rn(v66, v67);
v65 = v68;
} else {
double v69 = __ddiv_rn(v59, v51);
double v70 = __dmul_rn(v1, v69);
v65 = v70;
}
output[index] = v65;
}
)CUDA"},
    {nullptr, nullptr}};

// Context.orFinite: a and b.
inline constexpr Formula or_finite = {
    "or_finite", 2, 0, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, const float* input1, float* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
float v0 = input0[index];
float v1 = input1[index];
float v2 = __uint_as_float(0U);
float v3 = __fmul_rn(v0, v2);
float v4 = __uint_as_float(0U);
bool p5 = (v3 == v4);
float v6;
if (p5) {
v6 = v0;
} else {
float v7 = __uint_as_float(0U);
float v8 = __fmul_rn(v1, v7);
float v9 = __uint_as_float(0U);
bool p10 = (v8 == v9);
float v11;
if (p10) {
v11 = v1;
} else {
v11 = v0;
}
v6 = v11;
}
output[index] = v6;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, const double* input1, double* output, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
double v0 = input0[index];
double v1 = input1[index];
double v2 = __longlong_as_double((long long)0ULL);
double v3 = __dmul_rn(v0, v2);
double v4 = __longlong_as_double((long long)0ULL);
bool p5 = (v3 == v4);
double v6;
if (p5) {
v6 = v0;
} else {
double v7 = __longlong_as_double((long long)0ULL);
double v8 = __dmul_rn(v1, v7);
double v9 = __longlong_as_double((long long)0ULL);
bool p10 = (v8 == v9);
double v11;
if (p10) {
v11 = v1;
} else {
v11 = v0;
}
v6 = v11;
}
output[index] = v6;
}
)CUDA"},
    {nullptr, nullptr}};

// optim.Optimizer.weightedSquare: x; w.
inline constexpr Formula weighted_square = {
    "weighted_square", 1, 1, true,
    {R"CUDA(extern "C" __global__ void torchlean_kernel(const float* input0, float* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const float input1[1] = {__uint_as_float((unsigned int)word0)};
float v0 = input0[index];
unsigned long long u1 = 0ULL;
float v2 = input1[u1];
float v3 = __fmul_rn(v0, v0);
float v4 = __uint_as_float(3212836864U);
float v5 = __fmaf_rn(v4, v3, v3);
bool p6 = (v5 <= v5);
float v7;
if (p6) {
float v8 = __fmul_rn(v3, v2);
v7 = v8;
} else {
bool p9 = isnan(v0);
float v10;
if (p9) {
float v11 = __fadd_rn(v0, v0);
v10 = v11;
} else {
float v12 = __fmul_rn(v0, v2);
float v13 = __fmul_rn(v12, v0);
v10 = v13;
}
v7 = v10;
}
output[index] = v7;
}
)CUDA",
     R"CUDA(extern "C" __global__ void torchlean_kernel(const double* input0, double* output, unsigned long long count, unsigned long long word0) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
const double input1[1] = {__longlong_as_double((long long)word0)};
double v0 = input0[index];
unsigned long long u1 = 0ULL;
double v2 = input1[u1];
double v3 = __dmul_rn(v0, v0);
double v4 = __longlong_as_double((long long)13830554455654793216ULL);
double v5 = __fma_rn(v4, v3, v3);
bool p6 = (v5 <= v5);
double v7;
if (p6) {
double v8 = __dmul_rn(v3, v2);
v7 = v8;
} else {
bool p9 = isnan(v0);
double v10;
if (p9) {
double v11 = __dadd_rn(v0, v0);
v10 = v11;
} else {
double v12 = __dmul_rn(v0, v2);
double v13 = __dmul_rn(v12, v0);
v10 = v13;
}
v7 = v10;
}
output[index] = v7;
}
)CUDA"},
    {nullptr, nullptr}};

// Every formula, which `Buffer.pointwise` finds by its name.
inline constexpr const Formula* formulas[] = {
    &mean_update,
    &adam_first_moment,
    &adam_second_moment,
    &adam_parameter,
    &max,
    &min,
    &fmax,
    &fmin,
    &relu,
    &relu_bwd,
    &abs_bwd,
    &sqrt_clamp_negative,
    &sqrt_clamp_negative_bwd,
    &sqrt_bwd,
    &clamp,
    &clamp_bwd,
    &nan_to_num,
    &nan_to_num_bwd,
    &quotient,
    &dropout,
    &larger_share,
    &smaller_share,
    &huber_slope,
    &huber_terms,
    &lt,
    &le,
    &gt,
    &ge,
    &eq,
    &ne,
    &isnan,
    &isinf,
    &isfinite,
    &mask,
    &select,
    &axpy,
    &scaled_prod_exp,
    &sigmoid,
    &silu,
    &silu_bwd,
    &gelu,
    &gelu_bwd,
    &exp_bwd,
    &sin_bwd,
    &cos_bwd,
    &sinh_bwd,
    &cosh_bwd,
    &reciprocal_bwd,
    &mask_zero,
    &erf_bwd,
    &softplus,
    &softplus_smooth,
    &softplus_smooth_bwd,
    &bce_logits,
    &bce_logits_bwd,
    &neg_product,
    &safe_log,
    &safe_log_bwd,
    &or_finite,
    &weighted_square};

}  // namespace torchlean::pointwise
