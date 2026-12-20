/* Cases for bound_groundwater_exchange_head in the compiled VIC.
 *
 * Median Shale Hills bottom layer (0.3 m, Ksat 2399.4713 mm/day,
 * expt 15.1684, bubbling pressure 6.4994 cm, porosity 0.37, no residual).
 * The soil base is 0.6 m below land surface; D is the depth of the water
 * table below it. Amounts are mm/day, positive downward. Expected values
 * are the closed forms in the function's description:
 *   upward cap   A_n Ksat (psi_b / D)^n, n = 2 expt / (expt - 3)
 *   downward cap Ksat Se^expt
 */
#include <math.h>
#include <stdio.h>
#include <vic_run.h>

int
main(void)
{
    soil_con_struct s = {0};
    const double    kint = 0.02472991439530846 * 2399.4713, length = .3;
    const double    r[] = {.2886, .2886, .2886, .9, .9, .5};
    const double    depth[] = {1., 3., -.1, 1., 3., 2.};
    /* 0: dry soil, cap binds; 1: deeper, smaller cap; 2: water table above
     * the soil base, no upward cap; 3: wet soil, law below the drainage
     * cap; 4: wet soil, drainage cap binds; 5: half-saturated soil, upward
     * cap binds at 2 m. */
    const char     *names[] = {"dry_1m", "dry_3m", "above_base", "wet_1m",
                               "wet_3m", "mid_2m"};
    const double    expected[] = {-5.2962186354336, -0.34234519640352,
                                  -24723.096654446, 173.39022164956,
                                  485.34173676294, -0.94074931702347};
    int             failures = 0;

    s.depth[2] = .3;
    s.Ksat[2] = 2399.4713;
    s.expt[2] = 15.1684;
    s.bubble[2] = 6.4994;
    s.max_moist[2] = .37 * 300.;
    s.resid_moist[2] = 0.;
    puts("case,unbounded_mm_day,bounded_mm_day");
    for (int i = 0; i < 6; ++i) {
        double w = r[i] * s.max_moist[2];
        double head = -(.6 + depth[i]);
        double q = calc_groundwater_exchange_head(&s, 2, w, 0., .6, head,
                                                  length, kint, 1., 24);
        double bounded = 24. * bound_groundwater_exchange_head(
            &s, 2, w, .6, head, 24, q);
        int ok = fabs(bounded - expected[i]) <= 1.e-9 * fabs(expected[i]);
        failures += !ok;
        printf("%s,%.14g,%.14g%s\n", names[i], 24. * q, bounded,
               ok ? "" : " FAIL");
    }
    return failures != 0;
}
