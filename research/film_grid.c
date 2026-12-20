/* Numerical kernel for offline regeneration only. The existing Python solver
 * checks the result. No I/O, allocations, threads or third-party libraries.
 * Arrays use row-major order with wavelength as their last dimension.
 */
#include <stddef.h>

void accumulate_grid(size_t n, size_t bands,
                     const double *restrict boundary_r,
                     const double *restrict boundary_i,
                     const double *restrict upper_r,
                     const double *restrict upper_i,
                     const double *restrict lower_r,
                     const double *restrict lower_i,
                     double *restrict grid) {
    /* With t the reflection at air/film and z the returning wave,
       R = |t+z|^2 / |1+t*z|^2. Accumulate one polarization at a time.
       Keep the wavelength summation in its original order. */
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < bands; ++k) {
                size_t a = i * bands + k;
                size_t b = j * bands + k;
                double x = upper_r[a] * lower_r[b] - upper_i[a] * lower_i[b];
                double y = upper_r[a] * lower_i[b] + upper_i[a] * lower_r[b];
                double u = boundary_r[k], v = boundary_i[k];
                double re = 1.0 + u * x - v * y, im = u * y + v * x;
                sum += ((x + u) * (x + u) + (y + v) * (y + v)) / (re * re + im * im);
            }
            grid[i * n + j] += sum / (2.0 * bands);
        }
    }
}
