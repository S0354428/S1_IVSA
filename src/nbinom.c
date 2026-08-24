#include <math.h>
#include "nbinom.h"

double nb_log_pmf(int count, double mean, double dispersion)
{
    if (count < 0 || !isfinite(mean) || !isfinite(dispersion) ||
        mean <= 0.0 || dispersion <= 0.0) {
        return -INFINITY;
    }

    /* NB(r, mean) uses a positive mean and dispersion/r parameter. */
    double r = dispersion;
    double log_norm = lgamma((double)count + r) - lgamma(r) -
                      lgamma((double)count + 1.0);
    double log_p = log(r) - log(r + mean);
    double log_q = log(mean) - log(r + mean);
    return log_norm + r * log_p + (double)count * log_q;
}
