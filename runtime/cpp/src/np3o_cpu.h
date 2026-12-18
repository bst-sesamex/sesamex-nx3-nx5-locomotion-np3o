#pragma once
// CPU pre/post-processing for the NP3O Go2 policy (header-only, no dependencies). See runtime/python/np3o_common.py
// for the frame layout; both implementations must stay identical.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

namespace np3o {

constexpr int kFrame = 45, kHist = 5, kAct = 12, kWindow = kFrame * kHist;
constexpr float kObsClip = 100.f, kActionScale = 0.25f, kHipReduction = 0.5f, kFilterLast = 0.2f;
// default joint angles, Unitree order FR, FL, RR, RL x (hip, thigh, calf)
constexpr float kDefaultPos[kAct] = {-0.1f, 0.8f, -1.5f, 0.1f, 0.8f, -1.5f, -0.1f, 1.0f, -1.5f, 0.1f, 1.0f, -1.5f};

// One 45-d frame from raw robot signals. q, dq, last_action: Unitree order; cmd = (vx, vy, wz).
inline void make_frame(const float ang_vel[3], const float gravity[3], const float cmd[3], const float q[kAct],
                       const float dq[kAct], const float last_action[kAct], float out[kFrame]) {
  int k = 0;
  for (int i = 0; i < 3; ++i) out[k++] = ang_vel[i] * 0.25f;
  for (int i = 0; i < 3; ++i) out[k++] = gravity[i];
  out[k++] = cmd[0] * 2.0f;
  out[k++] = cmd[1] * 2.0f;
  out[k++] = cmd[2] * 0.25f;
  for (int i = 0; i < kAct; ++i) out[k++] = (q[i] - kDefaultPos[i]) * 1.0f;
  for (int i = 0; i < kAct; ++i) out[k++] = dq[i] * 0.05f;
  for (int i = 0; i < kAct; ++i) out[k++] = last_action[i];
  for (int i = 0; i < kFrame; ++i) out[i] = std::min(kObsClip, std::max(-kObsClip, out[i]));
}

// 5-frame sliding window; the first push fills every slot (training-env reset behaviour).
class History {
 public:
  void push(const float frame[kFrame]) {
    std::vector<float> f(frame, frame + kFrame);
    if (q_.empty()) q_.assign(kHist, f);
    else { q_.pop_front(); q_.push_back(f); }
  }
  void window(float out[kWindow]) const {
    for (int h = 0; h < kHist; ++h) std::copy(q_[h].begin(), q_[h].end(), out + h * kFrame);
  }

 private:
  std::deque<std::vector<float>> q_;
};

// float window -> padded int16 input buffer: clip(floor(x/s + 0.5), int16)
inline void quantize_window(const float* win, float scale, std::vector<int16_t>& buf, size_t pitch) {
  buf.assign(pitch, 0);
  for (int i = 0; i < kWindow; ++i) {
    const float v = std::floor(win[i] / scale + 0.5f);
    buf[i] = static_cast<int16_t>(std::min(32767.f, std::max(-32768.f, v)));
  }
}

inline void decode(const std::vector<int16_t>& raw, float scale, float act[kAct]) {
  for (int i = 0; i < kAct; ++i) act[i] = raw[i] * scale;
}

// raw action -> joint position target (rad); last_a = previous raw action
inline void action_to_target(const float a[kAct], const float last_a[kAct], float target[kAct]) {
  for (int i = 0; i < kAct; ++i) {
    const bool hip = (i % 3 == 0);
    const float s = kActionScale * (hip ? kHipReduction : 1.f);
    target[i] = kDefaultPos[i] + s * (kFilterLast * last_a[i] + (1.f - kFilterLast) * a[i]);
  }
}

}  // namespace np3o
