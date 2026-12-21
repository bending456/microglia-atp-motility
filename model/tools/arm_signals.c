/* Use the audited signal integrator in a clamped focal field. No mechanics
   here. The Python runner calls the same projected_step as the live solver. */
#include "sensitivity_kernels.c"

API int focal_advance(int n, const Params *params, const double *tab, const double *tab12,
                      const double *weights, double *states, const double *lengths,
                      const double *atp, const double *adp) {
    for(int i=0;i<n;i++){
        Cell c={0};
        c.e12=1.; c.eA=.05; c.e4=1.;
        Input in[C]={0};
        for(int j=0;j<K;j++) c.ell[j]=lengths[K*i+j];
        for(int j=0;j<C;j++){in[j].a=atp[C*i+j]; in[j].b=adp[C*i+j];}
        for(int j=0;j<88;j++) c.y[j]=states[88*i+j];
        advance(&c,params,tab,tab12,weights,in,0.);
        for(int j=0;j<88;j++) {
            if(!isfinite(c.y[j])) return 1;
            states[88*i+j]=c.y[j];
        }
    }
    return 0;
}
