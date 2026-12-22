// GARF 교합 추론 macOS C++ 예제 (LibTorch 2.8.0 arm64, TorchScript garf_ts_mac.pt) — T-019
//
// 사용법:
//   garf_infer_mac <garf_ts_mac.pt> <sample_dir> <cpu|mps> [num_samples=1] [num_steps=20] [initial=1] [repeat=3]
//                  [osi=1] [out.txt]
//   장치는 반드시 지정한다. mps를 요청했는데 쓸 수 없으면 종료 코드 2로 실패한다(CPU로 바꾸지 않음).
//   PYTORCH_ENABLE_MPS_FALLBACK=1이면 일부 연산이 몰래 CPU로 갈 수 있으므로 mps 실행을 거부한다(종료 코드 4).
//   initial=1: sample_dir/initial.f32 (K,2,7) 시작 자세 사용 → Python 기대 출력과 비교 가능.
//              0이면 모델 안에서 torch.randn (장치마다 생성기가 달라 CPU와 MPS의 시작 자세가 다름)
//   osi=1    : OSI(1단계 초기화) 후 본 추론 num_steps단계 (T-015 평가 설정)
//   TensorExpr 융합은 항상 끈다(Python 검증과 같은 수치).
//
// sample_dir 파일 (float32 little-endian):
//   lower_points.f32, lower_normals.f32   하악 점(mm)·단위 법선 (N,3), 학습은 2,500점
//   upper_points.f32, upper_normals.f32   상악 점(mm)·단위 법선 (M,3)
//   initial.f32 (선택)                     (K,2,7) [이동 3 + 사원수 wxyz]
//   expected_T_mm_{cpu|mps}.txt (선택)     Python 기대 출력 (K*4 줄 × 4) → 있으면 차이를 출력
// 출력: 상악 좌표(mm) → 하악 좌표(mm) 4x4 강체 변환 K개 (열벡터 R p + t), 항상 CPU float64.
#include <torch/mps.h>
#include <torch/script.h>
#include <torch/torch.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <ATen/detail/MPSHooksInterface.h>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static torch::Tensor read_f32(const std::string& path, int64_t cols) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize bytes = f.tellg();
    f.seekg(0);
    const int64_t n = static_cast<int64_t>(bytes / sizeof(float));
    if (n % cols != 0) throw std::runtime_error("size is not a multiple of " + std::to_string(cols) + " floats: " + path);
    torch::Tensor t = torch::empty({n / cols, cols}, torch::kFloat32);
    f.read(reinterpret_cast<char*>(t.data_ptr<float>()), bytes);
    return t;
}

static bool read_expected(const std::string& path, std::vector<double>& v) {
    std::ifstream f(path);
    if (!f) return false;
    double x;
    while (f >> x) v.push_back(x);
    return !v.empty();
}

static double peak_rss_mb() {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return static_cast<double>(u.ru_maxrss) / (1024.0 * 1024.0);   // macOS: 바이트 단위
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: garf_infer_mac <garf_ts_mac.pt> <sample_dir> <cpu|mps> [num_samples] [num_steps] "
                     "[initial 0|1] [repeat] [osi 0|1] [out.txt]\n";
        return 1;
    }
    const std::string model_path = argv[1], dir = argv[2], dev_name = argv[3];
    int64_t num_samples = argc > 4 ? std::stoll(argv[4]) : 1;
    const int64_t num_steps = argc > 5 ? std::stoll(argv[5]) : 20;
    const bool use_initial = argc > 6 ? std::stoi(argv[6]) != 0 : true;
    const int repeat = argc > 7 ? std::stoi(argv[7]) : 3;
    const bool osi = argc > 8 ? std::stoi(argv[8]) != 0 : true;
    const std::string out_path = argc > 9 ? argv[9] : "";

    if (dev_name != "cpu" && dev_name != "mps") {
        std::cerr << "device must be cpu or mps: " << dev_name << "\n";
        return 1;
    }
    const bool mps = dev_name == "mps";
    const char* fb = std::getenv("PYTORCH_ENABLE_MPS_FALLBACK");
    const std::string fallback = fb ? fb : "(unset)";
    std::cout << "LibTorch " << TORCH_VERSION << " | MPS available " << torch::mps::is_available()
              << " | PYTORCH_ENABLE_MPS_FALLBACK " << fallback << "\n";
    if (mps && !torch::mps::is_available()) {
        std::cerr << "MPS requested but not available\n";
        return 2;
    }
    if (mps && fallback == "1") {
        std::cerr << "MPS requested with PYTORCH_ENABLE_MPS_FALLBACK=1; refusing (CPU fallback would hide unsupported ops)\n";
        return 4;
    }
    torch::jit::setTensorExprFuserEnabled(false);
    torch::Device device = mps ? torch::Device(torch::kMPS) : torch::Device(torch::kCPU);
    auto sync = [&]() { if (mps) torch::mps::synchronize(); };
    c10::InferenceMode guard;

    auto tl = std::chrono::steady_clock::now();
    torch::jit::script::Module model = torch::jit::load(model_path, device);
    model.eval();
    std::cout << "load " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl).count() << " ms\n";

    torch::Tensor lp = read_f32(dir + "/lower_points.f32", 3).to(device);
    torch::Tensor ln = read_f32(dir + "/lower_normals.f32", 3).to(device);
    torch::Tensor up = read_f32(dir + "/upper_points.f32", 3).to(device);
    torch::Tensor un = read_f32(dir + "/upper_normals.f32", 3).to(device);
    torch::jit::IValue initial;                                   // None → 모델 안에서 torch.randn
    if (use_initial) {
        torch::Tensor init = read_f32(dir + "/initial.f32", 7).reshape({-1, 2, 7});
        num_samples = init.size(0);
        initial = init.to(device);
    }
    std::cout << "device " << device << " | lower " << lp.size(0) << " pts, upper " << up.size(0) << " pts | K "
              << num_samples << " | steps " << num_steps << " | osi " << osi << " | initial " << use_initial << "\n";

    std::vector<torch::jit::IValue> args{lp, ln, up, un, num_samples, num_steps, initial, osi};
    torch::Tensor T, T0;
    std::vector<double> times;
    size_t mps_peak = 0;
    int bad = 0;
    for (int r = 0; r < repeat; ++r) {
        if (!use_initial) {
            torch::manual_seed(0);
            if (mps) torch::mps::manual_seed(0);
        }
        sync();
        auto t0 = std::chrono::steady_clock::now();
        T = model.forward(args).toTensor();
        sync();
        T = T.cpu();                                             // MPS 모델도 CPU float64를 반환. 옮김 비용 포함
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        times.push_back(ms);
        if (mps) mps_peak = std::max(mps_peak, at::detail::getMPSHooks().getDriverAllocatedMemory());
        if (!torch::isfinite(T).all().item<bool>()) ++bad;
        if (r == 0) T0 = T.clone();
        double rep = (T - T0).abs().max().item<double>();
        if (repeat <= 10 || r % 10 == 9 || r == 0)
            std::cout << "run " << r << ": " << std::fixed << std::setprecision(1) << ms << " ms | max |T - T_run0| "
                      << std::scientific << std::setprecision(3) << rep << "\n";
    }
    if (T.scalar_type() != torch::kFloat64 || T.device() != torch::Device(torch::kCPU) || T.dim() != 3 ||
        T.size(1) != 4 || T.size(2) != 4) {
        std::cerr << "unexpected output " << T.scalar_type() << " " << T.device() << "\n";
        return 3;
    }
    std::cout << std::fixed << std::setprecision(6);
    for (int64_t k = 0; k < T.size(0); ++k) {
        torch::Tensor R = T[k].slice(0, 0, 3).slice(1, 0, 3);
        double orth = (R.matmul(R.t()) - torch::eye(3, torch::kFloat64)).abs().max().item<double>();
        std::cout << "T[" << k << "] (upper mm -> lower mm) det " << torch::det(R).item<double>() << " orth_err "
                  << std::scientific << orth << std::fixed << "\n";
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) std::cout << std::setw(13) << T[k][i][j].item<double>() << " ";
            std::cout << "\n";
        }
    }
    if (!out_path.empty()) {
        std::ofstream o(out_path);
        o << std::setprecision(17);
        auto a = T.contiguous();
        const double* p = a.data_ptr<double>();
        for (int64_t i = 0; i < a.numel(); ++i) o << p[i] << ((i % 4 == 3) ? "\n" : " ");
        std::cout << "saved " << out_path << "\n";
    }
    std::vector<double> exp;
    const std::string exp_path = dir + "/expected_T_mm_" + dev_name + ".txt";
    if (use_initial && read_expected(exp_path, exp) && static_cast<int64_t>(exp.size()) == T.numel()) {
        torch::Tensor E = torch::from_blob(exp.data(), {T.size(0), 4, 4}, torch::kFloat64).clone();
        double max_deg = 0.0, max_mm = 0.0;
        for (int64_t k = 0; k < T.size(0); ++k) {
            torch::Tensor Ra = T[k].slice(0, 0, 3).slice(1, 0, 3), Rb = E[k].slice(0, 0, 3).slice(1, 0, 3);
            torch::Tensor M = Ra.matmul(Rb.t());   // 작은 각에서도 정확한 atan2(|skew|, (tr-1)/2)
            auto m = M.accessor<double, 2>();
            const double sx = m[2][1] - m[1][2], sy = m[0][2] - m[2][0], sz = m[1][0] - m[0][1];
            const double s = 0.5 * std::sqrt(sx * sx + sy * sy + sz * sz), c = (m[0][0] + m[1][1] + m[2][2] - 1.0) / 2.0;
            max_deg = std::max(max_deg, std::atan2(s, c) * 57.29577951308232);
            max_mm = std::max(max_mm, (T[k].slice(0, 0, 3).select(1, 3) - E[k].slice(0, 0, 3).select(1, 3)).norm().item<double>());
        }
        std::cout << "vs " << exp_path << ": max rot " << std::scientific << std::setprecision(3) << max_deg
                  << " deg, max trans " << max_mm << " mm, max |dT| " << (T - E).abs().max().item<double>() << "\n";
    }
    const double first = times.front();
    std::vector<double> rest(times.begin() + (times.size() > 1 ? 1 : 0), times.end());
    std::sort(rest.begin(), rest.end());
    auto pct = [&](double q) { return rest[std::min(rest.size() - 1, static_cast<size_t>(q * (rest.size() - 1) + 0.5))]; };
    std::cout << std::fixed << std::setprecision(1) << "runs " << times.size() << " | non-finite " << bad
              << " | time ms: first " << first << " | after first: p50 " << pct(0.5) << " p95 " << pct(0.95)
              << " min " << rest.front() << " max " << rest.back() << "\n";
    std::cout << "peak RSS " << peak_rss_mb() << " MB";
    if (mps) std::cout << " | MPS driver allocated (max seen) " << static_cast<double>(mps_peak) / (1024.0 * 1024.0) << " MB";
    std::cout << "\n";
    return bad == 0 ? 0 : 5;
}
