#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

int main() {
    const std::string path = "data/covtype.data";
    const int num_features = 54;
    const int K = 7;
    const int max_iter = 20;

    std::ifstream file(path);
    if (!file.is_open()) {
        std::fprintf(stderr, "Error: no se pudo abrir %s\n", path.c_str());
        return 1;
    }

    std::vector<double> X;
    X.reserve(581012ULL * num_features);
    std::string line;
    size_t N = 0;

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        int col = 0;
        while (std::getline(ss, token, ',')) {
            if (col < num_features) {
                X.push_back(std::strtod(token.c_str(), nullptr));
            }
            ++col;
        }
        if (col != num_features + 1) {
            std::fprintf(stderr, "Fila %zu con numero inesperado de columnas: %d\n", N + 1, col);
            return 1;
        }
        ++N;
    }

    // Misma inicializacion de centroides que la version secuencial
    std::vector<double> centroids(K * num_features, 0.0);
    for (int k = 0; k < K; ++k) {
        for (int f = 0; f < num_features; ++f) {
            centroids[k * num_features + f] = X[k * num_features + f];
        }
    }

    std::vector<int> labels(N, 0);
    int num_threads_used = 1;

    auto t_start = std::chrono::steady_clock::now();

    for (int iter = 0; iter < max_iter; ++iter) {
        std::vector<double> sum_centroids(K * num_features, 0.0);
        std::vector<int> counts(K, 0);

        #pragma omp parallel
        {
            #pragma omp single
            {
                num_threads_used = omp_get_num_threads();
            }

            std::vector<double> local_sum(K * num_features, 0.0);
            std::vector<int> local_counts(K, 0);

            #pragma omp for schedule(static)
            for (size_t i = 0; i < N; ++i) {
                int best_k = 0;
                double best_dist = std::numeric_limits<double>::max();
                const size_t row_offset = i * num_features;

                for (int k = 0; k < K; ++k) {
                    double dist = 0.0;
                    const size_t c_offset = static_cast<size_t>(k) * num_features;
                    for (int f = 0; f < num_features; ++f) {
                        double diff = X[row_offset + f] - centroids[c_offset + f];
                        dist += diff * diff;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_k = k;
                    }
                }

                labels[i] = best_k;
                local_counts[best_k]++;
                const size_t best_c_offset = static_cast<size_t>(best_k) * num_features;
                for (int f = 0; f < num_features; ++f) {
                    local_sum[best_c_offset + f] += X[row_offset + f];
                }
            }

            #pragma omp critical
            {
                for (int k = 0; k < K; ++k) {
                    counts[k] += local_counts[k];
                    const size_t c_offset = static_cast<size_t>(k) * num_features;
                    for (int f = 0; f < num_features; ++f) {
                        sum_centroids[c_offset + f] += local_sum[c_offset + f];
                    }
                }
            }
        }

        // Recalcular centroides
        for (int k = 0; k < K; ++k) {
            const size_t c_offset = static_cast<size_t>(k) * num_features;
            if (counts[k] > 0) {
                for (int f = 0; f < num_features; ++f) {
                    centroids[c_offset + f] = sum_centroids[c_offset + f] / counts[k];
                }
            }
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();

    std::printf("K-Means OpenMP terminado (N=%zu, K=%d, iter=%d, hilos=%d)\n",
                N, K, max_iter, num_threads_used);
    std::printf("Tiempo de ejecucion: %.4f s\n", elapsed_sec);
    for (int k = 0; k < K; ++k) {
        int cnt = 0;
        for (size_t i = 0; i < N; ++i) {
            if (labels[i] == k) ++cnt;
        }
        std::printf("Cluster %d: %d puntos\n", k, cnt);
    }

    return 0;
}
