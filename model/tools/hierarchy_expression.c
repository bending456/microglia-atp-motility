/* Fixed, cell-specific relative P2Y12 abundance for the focal assay.
   Reuse the original advance routine, including its existing expression gate.
   The unit-abundance case is checked against focal_advance. */
#include "arm_signals.c"

API int focal_expression(int n, const Params *params, const double *tab,
        const double *tab12, const double *weights, double *states,
        const double *lengths, const double *atp, const double *adp, const double *e12) {
    for (int i=0; i<n; ++i) {
        Cell c={0};
        if (!(e12[i]>0.) || !isfinite(e12[i])) return 2;
        c.e12=e12[i]; c.eA=.05; c.e4=1.;
        Input in[C]={0};
        for (int j=0; j<K; ++j) c.ell[j]=lengths[K*i+j];
        for (int j=0; j<C; ++j) {
            in[j].a=atp[C*i+j]; in[j].b=adp[C*i+j];
        }
        for (int j=0; j<88; ++j) c.y[j]=states[88*i+j];
        advance(&c,params,tab,tab12,weights,in,0.);
        for (int j=0; j<88; ++j) {
            if (!isfinite(c.y[j])) return 1;
            states[88*i+j]=c.y[j];
        }
    }
    return 0;
}
