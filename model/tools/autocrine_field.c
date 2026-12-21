/* Linear response to a cell's own old release sites only. Entries of h are
   x,y,rate. Radius tables are ordered by lag, source kind, distance, species. */
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
API int sample_autocrine(int cells,int sites,int lags,int nrad,double dr,int detail,
                         const double *h,const double *pos,const double *tab,double *out){
    if(detail && sites!=13)return 1;
    for(int i=0;i<cells;i++){
        for(int lag=0;lag<lags;lag++){
            for(int j=0;j<13;j++){
                const double *src=h+((i*lags+lag)*13+j)*3;
                if(src[2]==0.)continue;
                const double *lut=tab+((lag*2+(j!=0))*nrad)*2;
                for(int k=0;k<sites;k++){
                    int p=i*sites+k;
                    double dx=pos[2*p]-src[0],dy=pos[2*p+1]-src[1];
                    double x=sqrt(dx*dx+dy*dy)/dr;
                    if(!(x>=0.) || x>=nrad-1)return 2;
                    int a=(int)x;
                    double u=x-a;
                    /* Zero is the soma. One is the same tip slot. Two is
                       all remaining tips. No other cell ever contributes. */
                    int part=(j==0)?0:(j==k?1:2);
                    double *q=out+(detail?(3*p+part)*2:p*2);
                    for(int b=0;b<2;b++){
                        const double *v=lut+2*a+b;
                        q[b]+=src[2]*(v[0]+u*(v[2]-v[0]));
                    }
                }
            }
        }
    }
    return 0;
}
