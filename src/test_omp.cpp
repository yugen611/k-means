#include <omp.h>
#include <cstdio>
int main() {
    #pragma omp parallel
    if (omp_get_thread_num() == 0) printf("OpenMP OK - Max threads: %d\n", omp_get_max_threads());
    return 0;
}
