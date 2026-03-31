#include <iostream>
#include <vector>
#include <omp.h>
#include <chrono>

using namespace std;

// Функція для заповнення матриць тестовими даними
void fillMatrix(vector<vector<int>>& matrix, int N, int value) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            matrix[i][j] = value;
        }
    }
}

int main() {
    int N = 1000; // Розмірність матриці
    
    // Оголошення матриць у спільній пам'яті (Shared Memory)
    vector<vector<int>> MA(N, vector<int>(N)), MB(N, vector<int>(N)),
                        MZ(N, vector<int>(N)), ME(N, vector<int>(N)),
                        MT(N, vector<int>(N)), T1(N, vector<int>(N)), T2(N, vector<int>(N));

    cout << "Starting parallel calculations for Variant 9..." << endl;
    auto start = chrono::high_resolution_clock::now();

    // Встановлення кількості потоків згідно з архітектурою
    omp_set_num_threads(4);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();

        // ЕТАП 1: Розподілений ввід даних (вимога варіанту)
        if (tid == 0) {
            fillMatrix(MZ, N, 10);
            fillMatrix(MA, N, 0); // Ініціалізація результуючої матриці
        } 
        else if (tid == 1) {
            fillMatrix(MB, N, 2);
        }
        else if (tid == 2) {
            fillMatrix(ME, N, 1);
        }
        else if (tid == 3) {
            fillMatrix(MT, N, 3);
        }

        // БАР'ЄР 1: Очікування завершення вводу всіма нитками
        #pragma omp barrier

        // ЕТАП 2: Обчислення T1 = ME * MT (Складність O(N^3))
        #pragma omp for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                T1[i][j] = 0;
                for (int k = 0; k < N; k++) {
                    T1[i][j] += ME[i][k] * MT[k][j];
                }
            }
        }

        // ЕТАП 3: Обчислення T2 = MZ - T1 (Складність O(N^2))
        #pragma omp for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                T2[i][j] = MZ[i][j] - T1[i][j];
            }
        }

        // БАР'ЄР 2: Гарантія готовності T2 перед фінальним множенням
        #pragma omp barrier

        // ЕТАП 4: Обчислення MA = MB * T2 (Складність O(N^3))
        #pragma omp for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                int sum = 0;
                for (int k = 0; k < N; k++) {
                    sum += MB[i][k] * T2[k][j];
                }
                MA[i][j] = sum;
            }
        }
    }

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> diff = end - start;

    cout << "Calculations finished in " << diff.count() << " seconds." << endl;
    cout << "Result sample MA[0][0] = " << MA[0][0] << endl;

    return 0;
}