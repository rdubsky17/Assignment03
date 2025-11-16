#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    if (argc < 2) {
        printf("Must specify matrix size N\n");
        return 1;
    }

    int N = atoi(argv[1]);
    if (N <= 0) {
        printf("N must be >0\n");
        return 1;
    }


    int num_threads = omp_get_num_procs();

    if (argc >= 3) { // second CL argument for num_threads
        num_threads = atoi(argv[2]);
        if (num_threads <= 0) {
            printf("Invalid thread count, using default\n");
            num_threads = omp_get_num_procs();
        }
    }

    omp_set_num_threads(num_threads);

    char hostname[256]; 
    gethostname(hostname, sizeof(hostname));

    double *A = malloc(N * N * sizeof(double));
    double *B = malloc(N * N * sizeof(double));
    double *C = malloc(N * N * sizeof(double));

    if (!A || !B || !C) {
        printf("Malloc failed\n");
        return 1;
    }

    srand(1);  // same seed as MPI version, will be able to compare CHECKSUM values with same N
    for (int i = 0; i < N * N; i++) {
        A[i] = rand() / (double)RAND_MAX;
        B[i] = rand() / (double)RAND_MAX;
        C[i] = 0.0;
    }
    

    double t_start = omp_get_wtime();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {   // iterating through each row in "chunk"
        for (int k = 0; k < N; k++) {   // each index in that row
            double localVal = A[i * N + k];
            for (int j = 0; j < N; j++) {   // each value in C column
                C[i * N + j] += localVal * B[k * N + j];
            }
        }
    }

    double t_end = omp_get_wtime();
    double parallel_time = t_end - t_start;

    double checksum = 0.0;
    for (int i = 0; i < N * N; i++) {
        checksum += C[i];
    }

    printf("OpenMP on host %s: N = %d, threads = %d, parallel_time = %.6f s, checksum = %.6f\n", hostname, N, num_threads, parallel_time, checksum);

    free(A);
    free(B);
    free(C);

    return 0;
}
