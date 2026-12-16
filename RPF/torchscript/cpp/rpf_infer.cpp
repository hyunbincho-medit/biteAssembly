// RPF 교합 추론 C++ 예제 (libtorch, TorchScript .pt)
//
// 사용법:
//   rpf_infer <rpf_bite.pt> <sample_dir> [cuda|cpu] [num_samples=1] [num_steps=50] [noise=0|1] [repeat=3] [tf32=0|1]
//   tf32=1: fp32 행렬곱을 TF32로 (RTX 30xx 이상에서 빨라짐, 정밀도 약간 낮음)
//
// sample_dir 안의 파일 (float32 little-endian, 점마다 x y z):
//   lower_points.f32, lower_normals.f32   하악 점(mm)·단위 법선, 학습은 2,500점
//   upper_points.f32, upper_normals.f32   상악 점(mm)·단위 법선, 학습은 2,500점
//   noise.f32 (선택)                       시작 잡음 (하악+상악 점 수, 3). noise=1이면 사용 → Python 결과와 비교 가능
// 출력: 상악 좌표(mm) → 하악 좌표(mm) 4x4 강체 변환 (num_samples개)
#include <torch/script.h>
#include <torch/torch.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static torch::Tensor read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize bytes = f.tellg();
    f.seekg(0);
    const int64_t n = static_cast<int64_t>(bytes / sizeof(float));
    if (n % 3 != 0) throw std::runtime_error("size is not a multiple of 3 floats: " + path);
    torch::Tensor t = torch::empty({n / 3, 3}, torch::kFloat32);
    f.read(reinterpret_cast<char*>(t.data_ptr<float>()), bytes);
    return t;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: rpf_infer <rpf_bite.pt> <sample_dir> [cuda|cpu] [num_samples] [num_steps] [noise 0|1] [repeat] [tf32 0|1]\n";
        return 1;
    }
    const std::string model_path = argv[1], dir = argv[2];
    const std::string dev_name = argc > 3 ? argv[3] : "cuda";
    const int64_t num_samples = argc > 4 ? std::stoll(argv[4]) : 1;
    const int64_t num_steps = argc > 5 ? std::stoll(argv[5]) : 50;
    const bool use_noise = argc > 6 ? std::stoi(argv[6]) != 0 : false;
    const int repeat = argc > 7 ? std::stoi(argv[7]) : 3;
    const bool tf32 = argc > 8 ? std::stoi(argv[8]) != 0 : false;
    at::globalContext().setAllowTF32CuBLAS(tf32);
    at::globalContext().setAllowTF32CuDNN(tf32);

    std::cout << "libtorch " << TORCH_VERSION << " | CUDA available: " << torch::cuda::is_available() << "\n";
    torch::Device device = (dev_name == "cuda" && torch::cuda::is_available()) ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    c10::InferenceMode guard;

    torch::jit::script::Module model = torch::jit::load(model_path, device);
    model.eval();

    torch::Tensor lp = read_f32(dir + "/lower_points.f32").to(device);
    torch::Tensor ln = read_f32(dir + "/lower_normals.f32").to(device);
    torch::Tensor up = read_f32(dir + "/upper_points.f32").to(device);
    torch::Tensor un = read_f32(dir + "/upper_normals.f32").to(device);
    torch::jit::IValue noise;                                  // None → 모델 안에서 torch.randn
    if (use_noise) noise = read_f32(dir + "/noise.f32").unsqueeze(0).to(device);
    std::cout << "device " << device << " | lower " << lp.size(0) << " pts, upper " << up.size(0) << " pts | tf32 " << tf32 << "\n";

    std::vector<torch::jit::IValue> args{lp, ln, up, un, num_samples, num_steps, noise};
    torch::Tensor T;
    for (int r = 0; r < repeat; ++r) {
        if (device.is_cuda()) torch::cuda::synchronize();
        auto t0 = std::chrono::steady_clock::now();
        T = model.forward(args).toTensor();
        if (device.is_cuda()) torch::cuda::synchronize();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "run " << r << ": " << std::fixed << std::setprecision(1) << ms << " ms\n";
    }
    T = T.cpu();
    std::cout << std::setprecision(6);
    for (int64_t k = 0; k < T.size(0); ++k) {
        std::cout << "T[" << k << "] (upper mm -> lower mm)\n";
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) std::cout << std::setw(12) << T[k][i][j].item<double>() << " ";
            std::cout << "\n";
        }
    }
    return 0;
}
