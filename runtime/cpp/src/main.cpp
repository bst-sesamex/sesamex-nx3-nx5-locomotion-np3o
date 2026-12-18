// NP3O Go2 policy demo/benchmark: float window -> int16 -> BSNN run+wait -> raw action -> joint target.
//   np3o_policy -m <.meta> --list <windows.txt> [-o result.jpg] [-w 10] [-l 3] [--dump actions.txt]
// windows.txt: one window per line, 225 floats (5 frames x 45). Every window is run `loops` times after warm-up;
// per-window medians are reported. dump line: 12 raw actions per window (last loop).
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "np3o_cpu.h"
#include "np3o_model.h"
#include "timing.h"

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void draw(const std::vector<float>& acts, size_t n, const std::string& path) {
  const int h = 360, w = 960;
  cv::Mat img(h, w, CV_8UC3, cv::Scalar(255, 255, 255));
  float lo = 1e9f, hi = -1e9f;
  for (float v : acts) { lo = std::min(lo, v); hi = std::max(hi, v); }
  lo -= 0.2f; hi += 0.2f;
  for (int j = 0; j < np3o::kAct; ++j) {
    const cv::Scalar col(37 * j % 200, 91 * j % 200, 53 * j % 200);
    std::vector<cv::Point> pts;
    for (size_t i = 0; i < n; ++i) {
      const float v = acts[i * np3o::kAct + j];
      pts.emplace_back(10 + static_cast<int>((w - 20) * i / std::max<size_t>(1, n - 1)),
                       static_cast<int>(h - 30 - (v - lo) / (hi - lo) * (h - 60)));
    }
    cv::polylines(img, pts, false, col, 1, cv::LINE_AA);
  }
  cv::putText(img, "NP3O Go2 policy on C1200 (C++): " + std::to_string(n) + " windows x 12 raw actions", {10, 18},
              cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
  cv::imwrite(path, img);
}

int main(int argc, char** argv) {
  std::string model_path = "../../model/c1200/np3o-go2-policy-c1200/np3o-go2-policy.meta";
  std::string list_path = "../../test_data/sample_windows.txt";
  std::string out_path = "../../test_data/np3o-go2-policy_inferresult.jpg", dump_path;
  int warmup = 10, loops = 3;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-m" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--list" && i + 1 < argc) list_path = argv[++i];
    else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
    else if (a == "-w" && i + 1 < argc) warmup = std::max(0, std::stoi(argv[++i]));
    else if (a == "-l" && i + 1 < argc) loops = std::max(1, std::stoi(argv[++i]));
  }

  std::vector<std::vector<float>> wins;
  {
    std::ifstream in(list_path);
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream ss(line);
      std::vector<float> w((std::istream_iterator<float>(ss)), std::istream_iterator<float>());
      if (w.size() == np3o::kWindow) wins.push_back(std::move(w));
    }
  }
  if (wins.empty()) {
    std::cerr << "no 225-float windows in " << list_path << std::endl;
    return 2;
  }
  Np3oModel model(model_path);
  if (!model.valid()) {
    std::cerr << "model initialization failed: " << model_path << std::endl;
    return 4;
  }
  const float s_in = model.input_scale(), s_out = model.action_scale();
  std::cout << "input scale " << s_in << " (padded " << model.input_elems() << " int16), action scale " << s_out
            << std::endl;

  // CPU self-check: pushing the 5 frames of window 0 one by one rebuilds the same window.
  {
    np3o::History hist;
    for (int h = 0; h < np3o::kHist; ++h) hist.push(wins[0].data() + h * np3o::kFrame);
    float w2[np3o::kWindow];
    hist.window(w2);
    std::cout << "history self-check: " << (std::equal(w2, w2 + np3o::kWindow, wins[0].begin()) ? "ok" : "MISMATCH")
              << std::endl;
  }

  std::ofstream dump;
  if (!dump_path.empty()) dump.open(dump_path);
  std::vector<int16_t> buf, raw;
  std::vector<double> pre_ms, inf_ms, post_ms, total_ms;
  std::vector<float> acts(wins.size() * np3o::kAct);
  Timing timer;
  for (int it = 0; it < warmup; ++it) {
    np3o::quantize_window(wins[0].data(), s_in, buf, model.input_elems());
    if (!model.run(buf, raw)) return 5;
  }
  for (int rep = 0; rep < loops; ++rep) {
    for (size_t k = 0; k < wins.size(); ++k) {
      timer.start();
      np3o::quantize_window(wins[k].data(), s_in, buf, model.input_elems());
      const double pre = timer.elapsed_ms();
      timer.start();
      if (!model.run(buf, raw)) return 5;
      const double inf = timer.elapsed_ms();
      timer.start();
      float a[np3o::kAct], tgt[np3o::kAct];
      np3o::decode(raw, s_out, a);
      np3o::action_to_target(a, wins[k].data() + (np3o::kHist - 1) * np3o::kFrame + 33, tgt);
      const double post = timer.elapsed_ms();
      pre_ms.push_back(pre); inf_ms.push_back(inf); post_ms.push_back(post); total_ms.push_back(pre + inf + post);
      std::copy(a, a + np3o::kAct, acts.begin() + k * np3o::kAct);
    }
  }
  if (dump.is_open())
    for (size_t k = 0; k < wins.size(); ++k) {
      for (int j = 0; j < np3o::kAct; ++j) dump << acts[k * np3o::kAct + j] << ' ';
      dump << '\n';
    }
  std::cout << "window 0 raw action:";
  for (int j = 0; j < np3o::kAct; ++j) std::cout << ' ' << acts[j];
  std::cout << std::endl;
  draw(acts, wins.size(), out_path);
  std::cout << "result: " << out_path << std::endl;
  const double inf = median(inf_ms), tot = median(total_ms);
  std::cout << "frames: " << inf_ms.size() << " (warmup " << warmup << ")" << std::endl;
  std::cout << "preprocess_median_ms: " << median(pre_ms) << std::endl;
  std::cout << "inference_median_ms: " << inf << " (FPS " << (inf > 0 ? 1000.0 / inf : 0) << ")" << std::endl;
  std::cout << "postprocess_median_ms: " << median(post_ms) << std::endl;
  std::cout << "total_median_ms: " << tot << " (end-to-end FPS " << (tot > 0 ? 1000.0 / tot : 0) << ")" << std::endl;
  return 0;
}
