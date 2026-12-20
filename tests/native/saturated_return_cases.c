/* Seven cases for calc_groundwater_saturated_return in the compiled VIC.
 *
 * One hourly, unfrozen three-layer column (0.1, 0.2, 0.3 m). The interface
 * conductivity and air-entry head are those of a Shale Hills field cell.
 * Heads are relative to land surface; upward amounts are positive mm per step.
 */
#include <math.h>
#include <stdio.h>
#include <vic_run.h>

int
main(void)
{
    soil_con_struct s = {0};
    const double    d[] = {.1, .2, .3}, ice[] = {0., 0., 0.};
    double          w[3];
    const double    k = 135.29228293842436, length = .3;
    const double    heads[] = {0., -.2, .1, -.5, -.5, .1, -.8};
    const double    deficit[] = {0., 0., 0., 10., 1., 1., 0.};
    const char     *names[] = {"hydrostatic", "below_land_full",
                               "above_land_full", "dry_soil", "fill_only",
                               "fill_then_seep", "downward"};
    int             failures = 0;

    for (int i = 0; i < 3; ++i) {
        s.depth[i] = d[i];
        s.Ksat[i] = 5470.7946326;
        s.max_moist[i] = 400. * d[i];
        s.resid_moist[i] = 0.;
        w[i] = s.max_moist[i];
    }
    s.bubble[2] = 11.3477462574;
    s.expt[2] = 14.91993835;
    puts("case,potential_up_mm,accepted_up_mm");
    for (int i = 0; i < 7; ++i) {
        w[2] = s.max_moist[2] - deficit[i];
        double potential = -calc_groundwater_exchange_head(
            &s, 2, w[2], 0., .6, heads[i], length, k, 1., 24);
        double accepted = potential > 0. ?
                          calc_groundwater_saturated_return(
            &s, 3, w, ice, potential, heads[i], length, k, 24) : potential;
        double seep = .1 / (length / k + .6 / s.Ksat[0]) / 24.;
        double expected[] = {0., 0., seep, potential, 1.,
                             1. + (1. - 1. / potential) * seep, potential};
        int    ok = fabs(accepted - expected[i]) < 1.e-9;
        if (i == 3) {
            ok = ok && accepted > 0. && accepted < deficit[i];
        }
        if (i == 6) {
            ok = ok && accepted < 0.;
        }
        failures += !ok;
        printf("%s,%.10g,%.10g%s\n", names[i], potential, accepted,
               ok ? "" : " FAIL");
    }
    return failures != 0;
}
