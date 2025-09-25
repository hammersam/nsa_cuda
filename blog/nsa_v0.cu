#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>
#include <limits>
#include <tuple>

// Native Sparse Attention baseline kernel following the DeepSeek NSA paper.
// The implementation keeps compression, selection, and sliding branches
// distinct so profiling can track each phase before optimisation passes.

namespace blog_baseline {
namespace {

constexpr int kMaxHeadDim = 512;    // query dimension upper bound
constexpr int kMaxValueDim = 512;   // value dimension upper bound
constexpr int kMaxTopK = 64;        // Top-K per token upper bound

struct CompressionResult {
  bool has_blocks;
  float out[kMaxValueDim];
  float lse;
  int topk[kMaxTopK];
  int topk_count;
  int evaluated_blocks;
};

struct SelectionResult {
  bool has_tokens;
  float out[kMaxValueDim];
};

struct SlidingResult {
  bool has_tokens;
  float out[kMaxValueDim];
};

__host__ __device__ inline int heads_per_group(int num_heads, int num_groups) {
  if (num_groups <= 0) {
    return num_heads > 0 ? num_heads : 1;
  }
  int per_group = num_heads / num_groups;
  return per_group > 0 ? per_group : 1;
}

template <typename acc_t>
struct TopKBuffer {
  acc_t scores[kMaxTopK];
  int indices[kMaxTopK];
  int capacity;

  __device__ TopKBuffer(int Ksel) {
    capacity = (Ksel < kMaxTopK) ? Ksel : kMaxTopK;
    for (int i = 0; i < kMaxTopK; ++i) {
      scores[i] = -std::numeric_limits<acc_t>::infinity();
      indices[i] = -1;
    }
  }

  __device__ void insert(acc_t score, int idx) {
    if (capacity <= 0) {
      return;
    }
    for (int pos = capacity - 1; pos >= 0; --pos) {
      if (score > scores[pos]) {
        if (pos + 1 < capacity) {
          scores[pos + 1] = scores[pos];
          indices[pos + 1] = indices[pos];
        }
        scores[pos] = score;
        indices[pos] = idx;
      } else {
        break;
      }
    }
  }
};

// --- Compression branch --------------------------------------------------

template <typename scalar_t, typename acc_t>
__device__ void compression_branch(const acc_t* __restrict__ q_vec,
                                   const scalar_t* __restrict__ k_cmp,
                                   const scalar_t* __restrict__ v_cmp,
                                   const int32_t* __restrict__ static_indices,
                                   int B, int G, int Nc,
                                   int D, int Dv,
                                   int b, int g, int t,
                                   int block_size,
                                   acc_t scale,
                                   bool use_dynamic_indices,
                                   int Ksel,
                                   CompressionResult* result) {
  result->has_blocks = false;
  result->lse = -std::numeric_limits<float>::infinity();
  result->topk_count = 0;
  result->evaluated_blocks = 0;
  for (int dv = 0; dv < Dv; ++dv) {
    result->out[dv] = 0.0f;
  }
  for (int i = 0; i < kMaxTopK; ++i) {
    result->topk[i] = -1;
  }

  const int blocks_up_to_t = (t + block_size) / block_size;
  const int max_block = (Nc < blocks_up_to_t) ? Nc : blocks_up_to_t;
  TopKBuffer<acc_t> topk_buf(use_dynamic_indices ? Ksel : 0);

  acc_t accum[kMaxValueDim];
  for (int dv = 0; dv < Dv; ++dv) {
    accum[dv] = static_cast<acc_t>(0);
  }

  bool has_logits = false;
  acc_t max_score = -std::numeric_limits<acc_t>::infinity();
  acc_t denom = static_cast<acc_t>(0);

  for (int blk = 0; blk < max_block; ++blk) {
    int block_start = blk * block_size;
    int block_end = block_start + block_size;
    if (block_end > t + 1) {
      block_end = t + 1;
    }
    if (block_end <= block_start) {
      continue;
    }

    const int k_offset = (((b * G + g) * Nc) + blk) * D;
    acc_t score = static_cast<acc_t>(0);
    for (int d = 0; d < D; ++d) {
      score += static_cast<acc_t>(k_cmp[k_offset + d]) * q_vec[d];
    }
    score *= scale;

    if (use_dynamic_indices && Ksel > 0) {
      topk_buf.insert(score, blk);
    }

    result->has_blocks = true;
    result->evaluated_blocks += 1;

    const int v_offset = (((b * G + g) * Nc) + blk) * Dv;

    // Online softmax update keeps denom/accum consistent in a single pass.

    if (!has_logits) {
      max_score = score;
      denom = static_cast<acc_t>(1);
      for (int dv = 0; dv < Dv; ++dv) {
        accum[dv] = static_cast<acc_t>(v_cmp[v_offset + dv]);
      }
      has_logits = true;
      continue;
    }

    if (score > max_score) {
      acc_t scale_factor = exp(max_score - score);
      denom = denom * scale_factor + static_cast<acc_t>(1);
      for (int dv = 0; dv < Dv; ++dv) {
        acc_t val = static_cast<acc_t>(v_cmp[v_offset + dv]);
        accum[dv] = accum[dv] * scale_factor + val;
      }
      max_score = score;
    } else {
      acc_t weight = exp(score - max_score);
      denom += weight;
      for (int dv = 0; dv < Dv; ++dv) {
        acc_t val = static_cast<acc_t>(v_cmp[v_offset + dv]);
        accum[dv] += weight * val;
      }
    }
  }

  if (!result->has_blocks) {
    return;
  }

  if (Ksel > 0) {
    if (use_dynamic_indices) {
      for (int i = 0; i < topk_buf.capacity; ++i) {
        int blk = topk_buf.indices[i];
        if (blk >= 0) {
          result->topk[result->topk_count++] = blk;
        }
      }
    } else if (static_indices != nullptr) {
      for (int i = 0; i < Ksel; ++i) {
        int blk = static_indices[i];
        if (blk >= 0 && blk < max_block) {
          result->topk[result->topk_count++] = blk;
        }
      }
    }
  }

  if (!has_logits || denom <= static_cast<acc_t>(0)) {
    return;
  }

  for (int dv = 0; dv < Dv; ++dv) {
    result->out[dv] = static_cast<float>(accum[dv] / denom);
  }
  result->lse = static_cast<float>(max_score + log(denom + static_cast<acc_t>(1e-9)));
}

// --- Selection branch ----------------------------------------------------

template <typename scalar_t, typename acc_t>
__device__ void selection_branch(const acc_t* __restrict__ q_vec,
                                 const scalar_t* __restrict__ k,
                                 const scalar_t* __restrict__ v,
                                 const int32_t* __restrict__ topk,
                                 int topk_count,
                                 int B, int H, int G, int N,
                                 int D, int Dv,
                                 int b, int h, int g, int t,
                                 int block_size,
                                 acc_t scale,
                                 SelectionResult* result) {
  result->has_tokens = false;
  for (int dv = 0; dv < Dv; ++dv) {
    result->out[dv] = 0.0f;
  }

  if (topk == nullptr || topk_count <= 0) {
    return;
  }

  acc_t accum[kMaxValueDim];
  for (int dv = 0; dv < Dv; ++dv) {
    accum[dv] = static_cast<acc_t>(0);
  }

  bool has_logits = false;
  acc_t max_score = -std::numeric_limits<acc_t>::infinity();
  acc_t denom = static_cast<acc_t>(0);

  for (int idx = 0; idx < topk_count; ++idx) {
    int blk = topk[idx];
    if (blk < 0) {
      continue;
    }
    int block_start = blk * block_size;
    int block_end = block_start + block_size;
    if (block_end > t + 1) {
      block_end = t + 1;
    }
    if (block_end <= block_start) {
      continue;
    }

    for (int pos = block_start; pos < block_end; ++pos) {
      const int k_offset = (((b * G + g) * N) + pos) * D;
      acc_t score = static_cast<acc_t>(0);
      for (int d = 0; d < D; ++d) {
        acc_t k_val = static_cast<acc_t>(k[k_offset + d]);
        score += k_val * q_vec[d];
      }
      score *= scale;

      const int v_offset = (((b * G + g) * N) + pos) * Dv;

      // Online softmax update keeps denom/accum consistent in a single pass.

      if (!has_logits) {
        max_score = score;
        denom = static_cast<acc_t>(1);
        for (int dv = 0; dv < Dv; ++dv) {
          accum[dv] = static_cast<acc_t>(v[v_offset + dv]);
        }
        has_logits = true;
        continue;
      }

      if (score > max_score) {
        acc_t scale_factor = exp(max_score - score);
        denom = denom * scale_factor + static_cast<acc_t>(1);
        for (int dv = 0; dv < Dv; ++dv) {
          acc_t val = static_cast<acc_t>(v[v_offset + dv]);
          accum[dv] = accum[dv] * scale_factor + val;
        }
        max_score = score;
      } else {
        acc_t weight = exp(score - max_score);
        denom += weight;
        for (int dv = 0; dv < Dv; ++dv) {
          acc_t val = static_cast<acc_t>(v[v_offset + dv]);
          accum[dv] += weight * val;
        }
      }
    }
  }

  if (!has_logits || denom <= static_cast<acc_t>(0)) {
    return;
  }

  for (int dv = 0; dv < Dv; ++dv) {
    result->out[dv] = static_cast<float>(accum[dv] / denom);
  }
  result->has_tokens = true;
}

// --- Sliding-window branch ----------------------------------------------

template <typename scalar_t, typename acc_t>
__device__ void sliding_branch(const acc_t* __restrict__ q_vec,
                               const scalar_t* __restrict__ k,
                               const scalar_t* __restrict__ v,
                               int B, int H, int G, int N,
                               int D, int Dv,
                               int b, int h, int g, int t,
                               int window_size,
                               acc_t scale,
                               SlidingResult* result) {
  result->has_tokens = false;
  for (int dv = 0; dv < Dv; ++dv) {
    result->out[dv] = 0.0f;
  }

  if (window_size <= 0) {
    return;
  }

  int start = t - window_size + 1;
  if (start < 0) {
    start = 0;
  }

  acc_t accum[kMaxValueDim];
  for (int dv = 0; dv < Dv; ++dv) {
    accum[dv] = static_cast<acc_t>(0);
  }

  bool has_logits = false;
  acc_t max_score = -std::numeric_limits<acc_t>::infinity();
  acc_t denom = static_cast<acc_t>(0);

  for (int pos = start; pos <= t; ++pos) {
    const int k_offset = (((b * G + g) * N) + pos) * D;
    acc_t score = static_cast<acc_t>(0);
    for (int d = 0; d < D; ++d) {
      acc_t k_val = static_cast<acc_t>(k[k_offset + d]);
      score += k_val * q_vec[d];
    }
    score *= scale;

    const int v_offset = (((b * G + g) * N) + pos) * Dv;

    // Online softmax update keeps denom/accum consistent in a single pass.

    if (!has_logits) {
      max_score = score;
      denom = static_cast<acc_t>(1);
      for (int dv = 0; dv < Dv; ++dv) {
        accum[dv] = static_cast<acc_t>(v[v_offset + dv]);
      }
      has_logits = true;
      continue;
    }

    if (score > max_score) {
      acc_t scale_factor = exp(max_score - score);
      denom = denom * scale_factor + static_cast<acc_t>(1);
      for (int dv = 0; dv < Dv; ++dv) {
        acc_t val = static_cast<acc_t>(v[v_offset + dv]);
        accum[dv] = accum[dv] * scale_factor + val;
      }
      max_score = score;
    } else {
      acc_t weight = exp(score - max_score);
      denom += weight;
      for (int dv = 0; dv < Dv; ++dv) {
        acc_t val = static_cast<acc_t>(v[v_offset + dv]);
        accum[dv] += weight * val;
      }
    }
  }

  if (!has_logits || denom <= static_cast<acc_t>(0)) {
    return;
  }

  for (int dv = 0; dv < Dv; ++dv) {
    result->out[dv] = static_cast<float>(accum[dv] / denom);
  }
  result->has_tokens = true;
}

// --- Branch kernels -------------------------------------------------------

template <typename scalar_t, typename acc_t>
__global__ void compression_kernel(const scalar_t* __restrict__ q,
                                   const scalar_t* __restrict__ k_cmp,
                                   const scalar_t* __restrict__ v_cmp,
                                   const int32_t* __restrict__ static_indices,
                                   float* __restrict__ cmp_out,
                                   float* __restrict__ lse_out,
                                   int32_t* __restrict__ topk_out,
                                   int32_t* __restrict__ topk_count_out,
                                   uint8_t* __restrict__ has_blocks_out,
                                   int B, int H, int G,
                                   int T, int Nc,
                                   int D, int Dv,
                                   int block_size,
                                   acc_t scale,
                                   bool use_dynamic_indices,
                                   int Ksel) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.z;
  if (b >= B || h >= H || t >= T || threadIdx.x > 0) {
    return;
  }

  const int g = h / heads_per_group(H, G);
  const int token_idx = ((b * H + h) * T) + t;

  acc_t q_vec[kMaxHeadDim];
  const int q_offset = token_idx * D;
  for (int d = 0; d < D; ++d) {
    q_vec[d] = static_cast<acc_t>(q[q_offset + d]);
  }

  CompressionResult cmp_res;
  compression_branch<scalar_t, acc_t>(
      q_vec,
      k_cmp, v_cmp,
      static_indices ? static_indices + token_idx * Ksel : nullptr,
      B, G, Nc, D, Dv,
      b, g, t, block_size, scale,
      use_dynamic_indices, Ksel,
      &cmp_res);

  has_blocks_out[token_idx] = cmp_res.has_blocks ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  lse_out[token_idx] = cmp_res.lse;
  topk_count_out[token_idx] = cmp_res.topk_count;

  if (cmp_out != nullptr) {
    float* dst = cmp_out + token_idx * Dv;
    for (int dv = 0; dv < Dv; ++dv) {
      dst[dv] = cmp_res.has_blocks ? cmp_res.out[dv] : 0.0f;
    }
  }

  if (topk_out != nullptr && Ksel > 0) {
    int32_t* dst = topk_out + token_idx * Ksel;
    for (int i = 0; i < Ksel; ++i) {
      dst[i] = (i < cmp_res.topk_count) ? cmp_res.topk[i] : -1;
    }
  }
}

template <typename scalar_t, typename acc_t>
__global__ void selection_kernel(const scalar_t* __restrict__ q,
                                 const scalar_t* __restrict__ k,
                                 const scalar_t* __restrict__ v,
                                 const int32_t* __restrict__ topk_in,
                                 const int32_t* __restrict__ topk_count_in,
                                 const uint8_t* __restrict__ has_blocks_in,
                                 float* __restrict__ sel_out,
                                 uint8_t* __restrict__ sel_mask_out,
                                 int B, int H, int G,
                                 int T, int N,
                                 int D, int Dv,
                                 int block_size,
                                 acc_t scale,
                                 int Ksel) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.z;
  if (b >= B || h >= H || t >= T || threadIdx.x > 0) {
    return;
  }

  const int g = h / heads_per_group(H, G);
  const int token_idx = ((b * H + h) * T) + t;

  const int32_t topk_count = (topk_count_in != nullptr) ? topk_count_in[token_idx] : 0;
  if (sel_mask_out != nullptr) {
    sel_mask_out[token_idx] = 0;
  }

  if (has_blocks_in != nullptr && has_blocks_in[token_idx] == 0) {
    if (sel_out != nullptr) {
      float* dst = sel_out + token_idx * Dv;
      for (int dv = 0; dv < Dv; ++dv) {
        dst[dv] = 0.0f;
      }
    }
    return;
  }

  acc_t q_vec[kMaxHeadDim];
  const int q_offset = token_idx * D;
  for (int d = 0; d < D; ++d) {
    q_vec[d] = static_cast<acc_t>(q[q_offset + d]);
  }

  const int32_t* topk_ptr = nullptr;
  if (topk_in != nullptr && Ksel > 0) {
    topk_ptr = topk_in + token_idx * Ksel;
  }

  SelectionResult sel_res;
  selection_branch<scalar_t, acc_t>(
      q_vec, k, v, topk_ptr, topk_count,
      B, H, G, N, D, Dv,
      b, h, g, t,
      block_size, scale,
      &sel_res);

  if (sel_out != nullptr) {
    float* dst = sel_out + token_idx * Dv;
    for (int dv = 0; dv < Dv; ++dv) {
      dst[dv] = sel_res.has_tokens ? sel_res.out[dv] : 0.0f;
    }
  }

  if (sel_mask_out != nullptr) {
    sel_mask_out[token_idx] = sel_res.has_tokens ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  }
}

template <typename scalar_t, typename acc_t>
__global__ void sliding_kernel(const scalar_t* __restrict__ q,
                               const scalar_t* __restrict__ k,
                               const scalar_t* __restrict__ v,
                               float* __restrict__ swa_out,
                               uint8_t* __restrict__ swa_mask_out,
                               int B, int H, int G,
                               int T, int N,
                               int D, int Dv,
                               int window_size,
                               acc_t scale) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.z;
  if (b >= B || h >= H || t >= T || threadIdx.x > 0) {
    return;
  }

  const int g = h / heads_per_group(H, G);
  const int token_idx = ((b * H + h) * T) + t;

  if (swa_mask_out != nullptr) {
    swa_mask_out[token_idx] = 0;
  }

  acc_t q_vec[kMaxHeadDim];
  const int q_offset = token_idx * D;
  for (int d = 0; d < D; ++d) {
    q_vec[d] = static_cast<acc_t>(q[q_offset + d]);
  }

  SlidingResult swa_res;
  sliding_branch<scalar_t, acc_t>(
      q_vec, k, v,
      B, H, G, N, D, Dv,
      b, h, g, t,
      window_size, scale,
      &swa_res);

  if (swa_out != nullptr) {
    float* dst = swa_out + token_idx * Dv;
    for (int dv = 0; dv < Dv; ++dv) {
      dst[dv] = swa_res.has_tokens ? swa_res.out[dv] : 0.0f;
    }
  }

  if (swa_mask_out != nullptr) {
    swa_mask_out[token_idx] = swa_res.has_tokens ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  }
}

template <typename scalar_t, typename acc_t>
__global__ void combine_kernel(const float* __restrict__ cmp_out,
                               const float* __restrict__ sel_out,
                               const float* __restrict__ swa_out,
                               const uint8_t* __restrict__ cmp_mask,
                               const uint8_t* __restrict__ sel_mask,
                               const uint8_t* __restrict__ swa_mask,
                               const scalar_t* __restrict__ g_cmp,
                               const scalar_t* __restrict__ g_slc,
                               const scalar_t* __restrict__ g_swa,
                               scalar_t* __restrict__ out,
                               int B, int H, int T, int Dv) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.z;
  if (b >= B || h >= H || t >= T || threadIdx.x > 0) {
    return;
  }

  const int token_idx = ((b * H + h) * T) + t;
  const int out_offset = token_idx * Dv;

  const acc_t g_cmp_val = static_cast<acc_t>(g_cmp[((b * T + t) * H) + h]);
  const acc_t g_slc_val = static_cast<acc_t>(g_slc[((b * T + t) * H) + h]);
  const acc_t g_swa_val = static_cast<acc_t>(g_swa[((b * T + t) * H) + h]);

  for (int dv = 0; dv < Dv; ++dv) {
    acc_t cmp_val = (cmp_mask != nullptr && cmp_mask[token_idx]) ? static_cast<acc_t>(cmp_out[out_offset + dv]) : static_cast<acc_t>(0);
    acc_t sel_val = (sel_mask != nullptr && sel_mask[token_idx]) ? static_cast<acc_t>(sel_out[out_offset + dv]) : static_cast<acc_t>(0);
    acc_t swa_val = (swa_mask != nullptr && swa_mask[token_idx]) ? static_cast<acc_t>(swa_out[out_offset + dv]) : static_cast<acc_t>(0);
    acc_t combined = g_cmp_val * cmp_val + g_slc_val * sel_val + g_swa_val * swa_val;
    out[out_offset + dv] = static_cast<scalar_t>(combined);
  }
}

} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> nsa_baseline_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& k_cmp,
    const at::Tensor& v_cmp,
    const at::Tensor& g_cmp,
    const at::Tensor& g_slc,
    const at::Tensor& g_swa,
    int64_t block_size,
    int64_t window_size,
    double scale,
    bool use_dynamic_indices,
    int64_t Ksel,
    c10::optional<at::Tensor> block_indices_opt) {
  TORCH_CHECK(q.is_cuda(), "q must be on CUDA");
  TORCH_CHECK(k.is_cuda() && v.is_cuda(), "k/v must be on CUDA");
  TORCH_CHECK(k_cmp.is_cuda() && v_cmp.is_cuda(), "compressed k/v must be on CUDA");
  TORCH_CHECK(g_cmp.is_cuda() && g_slc.is_cuda() && g_swa.is_cuda(), "gates must be on CUDA");

  auto q_ = q.contiguous();
  auto k_ = k.contiguous();
  auto v_ = v.contiguous();
  auto k_cmp_ = k_cmp.contiguous();
  auto v_cmp_ = v_cmp.contiguous();
  auto g_cmp_ = g_cmp.contiguous();
  auto g_slc_ = g_slc.contiguous();
  auto g_swa_ = g_swa.contiguous();

  const int64_t B = q_.size(0);
  const int64_t H = q_.size(1);
  const int64_t T = q_.size(2);
  const int64_t D = q_.size(3);
  const int64_t G = k_.size(1);
  const int64_t N = k_.size(2);
  const int64_t Dv = v_.size(3);
  const int64_t Nc = k_cmp_.size(2);

  TORCH_CHECK(D <= kMaxHeadDim, "baseline expects D <=", kMaxHeadDim);
  TORCH_CHECK(Dv <= kMaxValueDim, "baseline expects Dv <=", kMaxValueDim);
  TORCH_CHECK(Ksel <= kMaxTopK, "baseline expects Ksel <=", kMaxTopK);

  at::Tensor out = at::zeros({B, H, T, Dv}, q_.options());
  at::Tensor lse = at::full({B, H, T}, -std::numeric_limits<float>::infinity(), q_.options().dtype(at::kFloat));
  at::Tensor topk = at::full({B, H, T, static_cast<long>(Ksel)}, -1, q_.options().dtype(at::kInt));
  at::Tensor topk_count = at::zeros({B, H, T}, q_.options().dtype(at::kInt));

  at::Tensor cmp_out = at::zeros({B, H, T, Dv}, q_.options().dtype(at::kFloat));
  at::Tensor sel_out = at::zeros({B, H, T, Dv}, q_.options().dtype(at::kFloat));
  at::Tensor swa_out = at::zeros({B, H, T, Dv}, q_.options().dtype(at::kFloat));

  at::Tensor cmp_mask = at::zeros({B, H, T}, q_.options().dtype(at::kByte));
  at::Tensor sel_mask = at::zeros({B, H, T}, q_.options().dtype(at::kByte));
  at::Tensor swa_mask = at::zeros({B, H, T}, q_.options().dtype(at::kByte));

  const int64_t total = B * H * T;
  if (total == 0) {
    return {out, lse, topk};
  }

  const int32_t* static_ptr = nullptr;
  at::Tensor static_buf;
  if (block_indices_opt.has_value()) {
    static_buf = block_indices_opt.value().contiguous();
    TORCH_CHECK(!use_dynamic_indices, "Static indices provided but use_dynamic_indices=True");
    TORCH_CHECK(static_buf.size(-1) == Ksel, "static block indices must match Ksel");
    static_ptr = static_buf.data_ptr<int32_t>();
  }

  dim3 grid(static_cast<unsigned int>(B),
            static_cast<unsigned int>(H),
            static_cast<unsigned int>(T));
  dim3 block(1);

  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(at::Half, at::BFloat16, q_.scalar_type(), "nsa_baseline_branches", [&] {
    using acc_t = typename at::acc_type<scalar_t, true>::type;

    compression_kernel<scalar_t, acc_t><<<grid, block, 0, stream>>>(
        q_.data_ptr<scalar_t>(),
        k_cmp_.data_ptr<scalar_t>(),
        v_cmp_.data_ptr<scalar_t>(),
        static_ptr,
        cmp_out.data_ptr<float>(),
        lse.data_ptr<float>(),
        topk.numel() > 0 ? topk.data_ptr<int32_t>() : nullptr,
        topk_count.data_ptr<int32_t>(),
        cmp_mask.data_ptr<uint8_t>(),
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
        static_cast<int>(T), static_cast<int>(Nc),
        static_cast<int>(D), static_cast<int>(Dv),
        static_cast<int>(block_size),
        static_cast<acc_t>(scale),
        use_dynamic_indices,
        static_cast<int>(Ksel));

    if (Ksel > 0) {
      selection_kernel<scalar_t, acc_t><<<grid, block, 0, stream>>>(
          q_.data_ptr<scalar_t>(),
          k_.data_ptr<scalar_t>(),
          v_.data_ptr<scalar_t>(),
          topk.data_ptr<int32_t>(),
          topk_count.data_ptr<int32_t>(),
          cmp_mask.data_ptr<uint8_t>(),
          sel_out.data_ptr<float>(),
          sel_mask.data_ptr<uint8_t>(),
          static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
          static_cast<int>(T), static_cast<int>(N),
          static_cast<int>(D), static_cast<int>(Dv),
          static_cast<int>(block_size),
          static_cast<acc_t>(scale),
          static_cast<int>(Ksel));
    }

    if (window_size > 0) {
      sliding_kernel<scalar_t, acc_t><<<grid, block, 0, stream>>>(
          q_.data_ptr<scalar_t>(),
          k_.data_ptr<scalar_t>(),
          v_.data_ptr<scalar_t>(),
          swa_out.data_ptr<float>(),
          swa_mask.data_ptr<uint8_t>(),
          static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
          static_cast<int>(T), static_cast<int>(N),
          static_cast<int>(D), static_cast<int>(Dv),
          static_cast<int>(window_size),
          static_cast<acc_t>(scale));
    }

    combine_kernel<scalar_t, acc_t><<<grid, block, 0, stream>>>(
        cmp_out.data_ptr<float>(),
        sel_out.data_ptr<float>(),
        swa_out.data_ptr<float>(),
        cmp_mask.data_ptr<uint8_t>(),
        sel_mask.data_ptr<uint8_t>(),
        swa_mask.data_ptr<uint8_t>(),
        g_cmp_.data_ptr<scalar_t>(),
        g_slc_.data_ptr<scalar_t>(),
        g_swa_.data_ptr<scalar_t>(),
        out.data_ptr<scalar_t>(),
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(T), static_cast<int>(Dv));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {out, lse, topk};
}

} // namespace blog_baseline

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nsa_baseline_forward", &blog_baseline::nsa_baseline_forward, "Native Sparse Attention baseline forward");
}
