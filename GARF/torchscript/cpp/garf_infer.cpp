// GARF 교합 추론 C++ 예제 (LibTorch 2.8.0, TorchScript garf_ts.pt) — T-018
//
// 사용법:
//   garf_infer <garf_ts.pt> <sample_dir> [cuda|cpu] [num_samples=1] [num_steps=20] [initial=1] [repeat=3]
//              [fuser=0] [osi=1] [out.txt]
//   initial=1: sample_dir/initial.f32 (K,2,7) 시작 자세 사용 → Python 기대 출력과 비교 가능. 0이면 모델 안에서 torch.randn
//              (torch::manual_seed(0)으로 고정; 같은 장치의 Python torch.manual_seed(0)과 같은 잡음)
//   fuser=0  : TorchScript TensorExpr 융합 끔(기본). 켜면 두 번째 호출부터 CUDA 수치가 약 0.003° 달라짐
//   osi=1    : OSI(1단계 초기화) 후 본 추론 num_steps단계 (T-015 평가 설정)
//
// sample_dir 파일 (float32 little-endian):
//   lower_points.f32, lower_normals.f32   하악 점(mm)·단위 법선 (N,3), 학습은 2,500점
//   upper_points.f32, upper_normals.f32   상악 점(mm)·단위 법선 (M,3)
//   initial.f32 (선택)                     (K,2,7) [이동 3 + 사원수 wxyz], 부품 0(하악)은 모델이 항등으로 덮어씀
//   expected_T_mm_{cuda|cpu}.txt (선택)    Python 기대 출력 (K*4 줄 × 4) → 있으면 차이를 출력
// 출력: 상악 좌표(mm) → 하악 좌표(mm) 4x4 강체 변환 K개 (열벡터 R p + t)
#include <torch/script.h>
#include <torch/torch.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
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

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: garf_infer <garf_ts.pt> <sample_dir> [cuda|cpu] [num_samples] [num_steps] [initial 0|1] "
                     "[repeat] [fuser 0|1] [osi 0|1] [out.txt]\n";
        return 1;
    }
    const std::string model_path = argv[1], dir = argv[2];
    const std::string dev_name = argc > 3 ? argv[3] : "cuda";
    int64_t num_samples = argc > 4 ? std::stoll(argv[4]) : 1;
    const int64_t num_steps = argc > 5 ? std::stoll(argv[5]) : 20;
    const bool use_initial = argc > 6 ? std::stoi(argv[6]) != 0 : true;
    const int repeat = argc > 7 ? std::stoi(argv[7]) : 3;
    const bool fuser = argc > 8 ? std::stoi(argv[8]) != 0 : false;
    const bool osi = argc > 9 ? std::stoi(argv[9]) != 0 : true;
    const std::string out_path = argc > 10 ? argv[10] : "";

    torch::jit::setTensorExprFuserEnabled(fuser);
    std::cout << "LibTorch " << TORCH_VERSION << " | CUDA available " << torch::cuda::is_available()
              << " | devices " << static_cast<int>(torch::cuda::device_count()) << " | fuser " << fuser << "\n";
    const bool cuda = dev_name == "cuda";
    if (cuda && !torch::cuda::is_available()) {
        std::cerr << "CUDA requested but not available\n";
        return 2;
    }
    torch::Device device = cuda ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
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
    for (int r = 0; r < repeat; ++r) {
        if (!use_initial) torch::manual_seed(0);
        if (device.is_cuda()) torch::cuda::synchronize();
        auto t0 = std::chrono::steady_clock::now();
        T = model.forward(args).toTensor();
        if (device.is_cuda()) torch::cuda::synchronize();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        times.push_back(ms);
        T = T.cpu();
        if (r == 0) T0 = T.clone();
        double rep = (T - T0).abs().max().item<double>();
        std::cout << "run " << r << ": " << std::fixed << std::setprecision(1) << ms << " ms | max |T - T_run0| "
                  << std::scientific << std::setprecision(3) << rep << "\n";
    }
    if (T.scalar_type() != torch::kFloat64 || T.dim() != 3 || T.size(1) != 4 || T.size(2) != 4) {
        std::cerr << "unexpected output\n";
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
    const std::string exp_path = dir + "/expected_T_mm_" + (device.is_cuda() ? "cuda" : "cpu") + ".txt";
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
    std::sort(times.begin(), times.end());
    std::cout << std::fixed << std::setprecision(1) << "time ms: first " << first << " median "
              << times[times.size() / 2] << " min " << times.front() << "\n";
    return 0;
}
