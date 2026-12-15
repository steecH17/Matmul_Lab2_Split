#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

#ifdef WITH_CUDA
std::vector<double> gpu_bench(const float*, const float*, float*, int, int, int, int);
#endif

// A row is independent of every other output row.
__attribute__((noinline, optimize("no-tree-vectorize")))
void scalar_row(const float* a, const float* b, float* c, int n) {
    std::fill(c, c+n, 0.0f);
    for (int k = 0; k < n; ++k) {
        const float v = a[k];
        const float* row = b + size_t(k)*n;
        for (int j = 0; j < n; ++j) c[j] += v * row[j];
    }
}

void naive(const float* a, const float* b, float* c, int n) {
    for (int i = 0; i < n; ++i)
        scalar_row(a+size_t(i)*n, b, c+size_t(i)*n, n);
}

void parallel(const float* a, const float* b, float* c, int n, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < n; ++i)
        scalar_row(a+size_t(i)*n, b, c+size_t(i)*n, n);
}

void simd(const float* a, const float* b, float* c, int n, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < n; ++i) {
        float* out = c + size_t(i)*n;
        const float* ar = a + size_t(i)*n;
        std::fill(out, out+n, 0.0f);
        for (int k = 0; k < n; ++k) {
            float v = ar[k];
            const float* row = b + size_t(k)*n;
            #pragma omp simd
            for (int j = 0; j < n; ++j) out[j] += v * row[j];
        }
    }
}

template<class F> std::vector<double> bench(F f, int warmup, int repeats) {
    for (int i=0; i<warmup; ++i) f();
    std::vector<double> times;
    for (int i=0; i<repeats; ++i) {
        auto start=std::chrono::steady_clock::now();
        f();
        auto end=std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double,std::milli>(end-start).count());
    }
    return times;
}

void read_matrix(std::ifstream& in, std::vector<float>& x) {
    if (!in.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(float)))
        throw std::runtime_error("Cannot read matrix");
}

int main(int argc, char** argv) {
    if (argc != 7) throw std::runtime_error("Usage: matmul N version threads warmup repeats input.bin");
    int n=std::stoi(argv[1]), threads=std::stoi(argv[3]);
    int warmup=std::stoi(argv[4]), repeats=std::stoi(argv[5]);
    std::string version=argv[2];
    if (n<1 || threads<1 || warmup<1 || repeats<3) throw std::runtime_error("Invalid arguments");
    size_t count=size_t(n)*n;
    std::vector<float> a(count), b(count), ref(count), c(count);
    std::ifstream in(argv[6], std::ios::binary);
    read_matrix(in,a); read_matrix(in,b); read_matrix(in,ref);
    omp_set_dynamic(0);
    std::vector<double> times;
    if (version=="Naive") times=bench([&]{naive(a.data(),b.data(),c.data(),n);},warmup,repeats);
    else if (version=="OMP") times=bench([&]{parallel(a.data(),b.data(),c.data(),n,threads);},warmup,repeats);
    else if (version=="OMP+SIMD") times=bench([&]{simd(a.data(),b.data(),c.data(),n,threads);},warmup,repeats);
#ifdef WITH_CUDA
    else if (version=="CUDA naive" || version=="CUDA shared" || version=="CUDA register") {
        int kind=version=="CUDA naive"?0:version=="CUDA shared"?1:2;
        times=gpu_bench(a.data(),b.data(),c.data(),n,kind,warmup,repeats);
    }
#endif
    else throw std::runtime_error("Unknown version");
    double max_abs=0,max_rel=0; size_t failures=0;
    for (size_t i=0;i<count;++i) {
        if (!std::isfinite(c[i]) || !std::isfinite(ref[i])) throw std::runtime_error("Nonfinite result");
        double d=std::abs(double(c[i])-ref[i]);
        max_abs=std::max(max_abs,d);
        max_rel=std::max(max_rel,d/std::max(std::abs(double(ref[i])),1e-6));
        if (d>2e-4+5e-4*std::abs(double(ref[i]))) ++failures;
    }
    auto sorted=times; std::sort(sorted.begin(),sorted.end());
    double median=sorted[sorted.size()/2];
    if (median<=0 || !std::isfinite(median)) throw std::runtime_error("Invalid timer result");
    std::cout << std::setprecision(12) << median << ',' << max_abs << ',' << max_rel << ',' << failures << ',';
    for (size_t i=0;i<times.size();++i) std::cout << (i?";":"") << times[i];
    std::cout << '\n';
    return failures?2:0;
}
