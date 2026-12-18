#pragma once
// BSNN wrapper for the NP3O Go2 policy package: 1 input (obs_hist INT16), 1 output (action INT16).
#include <bsnn.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

class Np3oModel {
 public:
  explicit Np3oModel(const std::string& meta_path) {
    if (!check(bsnn_init(&ctx_, meta_path.c_str(), BSNN_FLAG_ENABLE_BUFFER_OUTSIDE, 0, BSNN_CORE_MASK_AUTO),
               "bsnn_init"))
      return;
    int inputs = 0, outputs = 0;
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS, &inputs, sizeof(inputs)), "query inputs") ||
        !check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &outputs, sizeof(outputs)), "query outputs") ||
        inputs != 1 || outputs != 1) {
      std::cerr << "unexpected tensor count: " << inputs << ", " << outputs << std::endl;
      return;
    }
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR, &in_attr_, sizeof(in_attr_)), "query input attr") ||
        !check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, &out_attr_, sizeof(out_attr_)), "query output attr"))
      return;
    size_t internal_size = 0;
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal_size, sizeof(internal_size)),
               "query internal size") || internal_size == 0)
      return;
    internal_mem_ = bsnn_mem_create(ctx_, internal_size);
    if (!internal_mem_ || !check(bsnn_set_internal_mem(ctx_, 0, internal_mem_), "set internal mem")) return;
    in_mem_ = bsnn_mem_create(ctx_, in_attr_.size);
    if (!in_mem_ || !check(bsnn_set_input_mem(ctx_, 0, 0, in_mem_), "set input")) return;
    out_mem_ = bsnn_mem_create(ctx_, out_attr_.size);
    if (!out_mem_ || !check(bsnn_set_output_mem(ctx_, 0, 0, out_mem_), "set output")) return;
    data_unit_ = bsnn_get_dataunit(ctx_);
    if (!data_unit_) {
      std::cerr << "get BSNN data unit failed" << std::endl;
      return;
    }
    initialized_ = true;
  }

  ~Np3oModel() {
    if (data_unit_) bsnn_put_dataunit(ctx_, data_unit_);
    if (in_mem_) bsnn_mem_destroy(ctx_, in_mem_);
    if (out_mem_) bsnn_mem_destroy(ctx_, out_mem_);
    if (internal_mem_) bsnn_mem_destroy(ctx_, internal_mem_);
    if (ctx_) bsnn_deinit(ctx_);
  }

  bool valid() const { return initialized_; }
  size_t input_elems() const { return in_attr_.size / sizeof(int16_t); }  // padded (pitch) element count
  float input_scale() const { return scale(in_attr_, 1.0f / 4096.0f); }
  float action_scale() const { return scale(out_attr_, 1.0f / 4096.0f); }

  // in: padded int16 buffer (input_elems()); out: raw int16 output (padded to pitch 16, first 12 valid)
  bool run(const std::vector<int16_t>& in, std::vector<int16_t>& out) {
    if (!initialized_ || in.size() * sizeof(int16_t) > in_mem_->size) return false;
    std::memcpy(in_mem_->va, in.data(), in.size() * sizeof(int16_t));
    if (!check(bsnn_mem_sync(ctx_, in_mem_, BSNN_MEM_SYNC_TO_DEVICE), "sync input")) return false;
    bsnn_infer infer{};
    infer.timeout_ms = 5000;
    infer.dataunit = data_unit_;
    if (!check(bsnn_run(ctx_, &infer), "bsnn_run") || !check(bsnn_wait(ctx_, &infer), "bsnn_wait")) return false;
    if (!check(bsnn_mem_sync(ctx_, out_mem_, BSNN_MEM_SYNC_FROM_DEVICE), "sync output")) return false;
    out.resize(out_mem_->size / sizeof(int16_t));
    std::memcpy(out.data(), out_mem_->va, out_mem_->size);
    return true;
  }

 private:
  static float scale(const bsnn_tensor_attr& a, float fallback) {
    if (!a.quant || !a.quant->quantized || a.quant->channel_count <= 0) return fallback;
    return a.quant->quant_infos[0].scale;
  }
  bool check(BSNN_RET ret, const char* name) {
    if (ret != BSNN_SUCCESS) {
      std::cerr << name << " failed: " << ret << std::endl;
      return false;
    }
    return true;
  }

  BSNN_CTX ctx_ = nullptr;
  BSNN_DATAUNIT data_unit_ = nullptr;
  BSNN_MEM internal_mem_ = nullptr, in_mem_ = nullptr, out_mem_ = nullptr;
  bsnn_tensor_attr in_attr_{}, out_attr_{};
  bool initialized_ = false;
};
