/* One-way release signals. The shared receptor and bulk states are read-only.
   Inputs are Gq agonist fraction, Gi, J4, J7, bulk cytosolic Ca in µM. */
#include "sensitivity_kernels.c"

static void local_rhs(double *dy,const double *x,const double *a,const double *b,
                      double t,double leak,double tau){
    double drive[5];
    for(int k=0;k<5;k++)drive[k]=a[k]+t*(b[k]-a[k]);
    ca_rhs(dy,x,drive[0],drive[1],drive[2]+drive[3],leak);
    dy[2]+=(drive[4]-x[2])/tau;
}

API int armca_step(int sites,double tau,double leak,const double *before,
                   const double *after,double *state){
    /* An absent branch has all six states cleared, including Ca. */
    for(int i=0;i<sites;i++){
        double *x=state+6*i;
        if(x[2]==0.)continue;
        const double *a=before+5*i,*b=after+5*i;
        for(int j=0;j<50;j++){
            double dy[6],half[6];
            local_rhs(dy,x,a,b,j/50.,leak,tau);
            for(int k=0;k<6;k++)half[k]=x[k]+.05*dy[k];
            local_rhs(dy,half,a,b,(j+.5)/50.,leak,tau);
            for(int k=0;k<6;k++)x[k]+=.1*dy[k];
            if(!(x[2]>0.) || !(x[3]>0.))return 1;
        }
        for(int k=0;k<6;k++)if(!isfinite(x[k]))return 2;
    }
    return 0;
}
