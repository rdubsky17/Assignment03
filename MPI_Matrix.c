#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char hostname[256];
    gethostname(hostname, sizeof(hostname));

    if (argc < 2) {
        if (rank == 0)
            printf("Must Specify size of Array\n");

        MPI_Abort(MPI_COMM_WORLD, 1); // abort makes sure other processes also stop.
    }

    int N = atoi(argv[1]);
    if (N <= 0) {
        if (rank == 0)
            printf("N must be >0\n");

        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (N % size != 0) {
        if (rank == 0)
            printf("Matrix size must be a multiple of -np for this implementation\n");
        
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int rows_per_proc = N / size;

    // Our three global matrices, C = A * B
    double *A_global = NULL;
    double *C_global = NULL;

    if (rank == 0) {
        A_global = malloc(N * N * sizeof(double));
        C_global = malloc(N * N * sizeof(double));

        if (!A_global || !C_global) {
            printf("Malloc failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // chunks of matrix sent to each process. B is not included since the whole matrix is needed for each process.
    double *A_local = malloc(rows_per_proc * N * sizeof(double));
    double *C_local = malloc(rows_per_proc * N * sizeof(double));
    double *B = malloc(N * N * sizeof(double));


    if (!A_local || !B || !C_local) {
        printf("Local Malloc failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 0) {
        srand(1);
        for (int i = 0; i < N * N; i++) {
            A_global[i] = (double)rand() / RAND_MAX; // this will set each value to a double 0-1
            B[i] = (double)rand() / RAND_MAX;
        }
    }

    double t_start = MPI_Wtime();

    MPI_Scatter(A_global, rows_per_proc * N, MPI_DOUBLE, A_local, rows_per_proc * N, MPI_DOUBLE, 0, MPI_COMM_WORLD); // will send each process its chunk of A, and each rank stores it into A_local

    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD); // sends entire B matrix to each process

    // Initializing local arrays to 0 since matrix multiplation includes sums.
    for (int i = 0; i < rows_per_proc * N; i++) {
        C_local[i] = 0.0;
    }

    double t_local_start = MPI_Wtime();

    for (int i = 0; i < rows_per_proc; i++) { // looping through designated rows
        for (int k = 0; k < N; k++) {   // looping through each column
            double localVal = A_local[i * N + k];
            for (int j = 0; j < N; j++) { // looping through each column index in B
                C_local[i * N + j] += localVal * B[k * N + j];
            }
        }
    }

    double t_local_end = MPI_Wtime();
    double local_time = t_local_end - t_local_start;

    printf("Rank %d ran on host %s, local_time = %.6f s\n", rank, hostname, local_time);

    MPI_Gather(C_local, rows_per_proc * N, MPI_DOUBLE, C_global, rows_per_proc * N, MPI_DOUBLE, 0, MPI_COMM_WORLD); // Returns each C_Local into C_Global, filling the matrix

    double total_time = MPI_Wtime() - t_start;

    if (rank == 0) {
        // Checksum here, not very useful unless compared with different process count / openMP.
        double checksum = 0.0;
        for (int i = 0; i < N * N; i++) {
            checksum += C_global[i];
        }

        printf("MPI: N = %d, procs = %d, total_time (including communication) = %.6f s, checksum = %.6f\n", N, size, total_time, checksum);
    }

    free(A_local);
    free(C_local);
    free(B);

    if (rank == 0) {
        free(A_global);
        free(C_global);
    }

    MPI_Finalize();
    return 0;
}
