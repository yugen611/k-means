#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main() {
    const std::string path = "data/covtype.data";
    const int num_features = 54;

    std::ifstream file(path);
    if (!file.is_open()) {
        std::fprintf(stderr, "Error: no se pudo abrir %s\n", path.c_str());
        return 1;
    }

    std::vector<double> X;
    std::vector<int> y;
    X.reserve(581012ULL * num_features);
    y.reserve(581012ULL);

    std::string line;
    size_t rows = 0;

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        int col = 0;

        while (std::getline(ss, token, ',')) {
            if (col < num_features) {
                X.push_back(std::strtod(token.c_str(), nullptr));
            } else if (col == num_features) {
                y.push_back(std::atoi(token.c_str()));
            }
            ++col;
        }

        if (col != num_features + 1) {
            std::fprintf(stderr, "Fila %zu con numero inesperado de columnas: %d\n", rows + 1, col);
            return 1;
        }
        ++rows;
    }

    std::printf("Filas leidas: %zu\n", rows);
    std::printf("Caracteristicas por fila: %d\n", num_features);
    std::printf("Total elementos en X: %zu\n", X.size());
    std::printf("Primera fila - feat[0]: %.1f, feat[1]: %.1f, clase y[0]: %d\n",
                X[0], X[1], y[0]);
    return 0;
}
