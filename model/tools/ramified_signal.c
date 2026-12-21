/* The 61-site kernel supplies the kinetic lookup, diffusion solve, exchange
   and the unbranched path. The extra state is two scalars per daughter tip. */
#include "emergence_signal.c"

enum { PRIMARY = 61, SITES = 79, POINTS = 13 };

/* Same tree elimination as factor(), but accumulate the residual conductance
   of each child directly. Subtracting two O(1/d^2) terms loses precision
   for the last segments of almost retracted daughters. */
static void branch_factor(Tree *m,int n,const int *parent,const double *area,
                          const double *dx,const double *part,double Dh) {
    for(int i=0;i<n;i++)m->piv[i]=1.;
    for(int i=n-1;i>0;i--){
        int j=parent[i];
        double g=2.*Dh*(area[i]/dx[i])/(dx[i]/part[i]+dx[j]/part[j]);
        double a=g/(area[j]*part[j]), b=g/(area[i]*part[i]);
        double residual=m->piv[i];
        m->piv[i]+=b;
        m->up[i]=b/m->piv[i];
        m->from_parent[i]=a;
        m->piv[j]+=a*(residual/m->piv[i]);
    }
}

API int ramified_step(int cells,int sub,const Params *p,const double *tab,
    const double *tab4,const double *tab12,const double *weights,const double *rest,
    const double *config,const double *expr,const double *mean_atp,const double *ligand,
    const double *areas,const double *lengths,double *Y,double *population,double *pool,
    double *daughter){
    if(sub<1 || 50%sub) return 1;
    const double h=DT/sub, d12=config[0], d4=config[1], capture=config[2],
        r12=config[3], r4=config[4], reserve=config[5], fraction=config[6];
    for(int c=0;c<cells;c++){
        double *y=Y+88*c, *x=y+26, *stored=population+SITES*NSPEC*c;
        const double *surface=areas+SITES*c,*span=lengths+SITES*c;
        const double *local=ligand+2*SITES*c;
        /* Pack only present shafts. A vacant slot contributes no ligand,
           signaling, membrane area, exchange, flux or shared weight. */
        int slot[SITES],parent[SITES],tip[POINTS],n=PRIMARY,points=C;
        double *gi[POINTS],*pip[POINTS],w[POINTS],denom=C;
        for(int i=0;i<PRIMARY;i++){
            slot[i]=i;
            parent[i]=(i%10==1 || !i)?0:i-1;
        }
        for(int j=0;j<C;j++){
            tip[j]=10*j;
            gi[j]=y+36+7*j; pip[j]=gi[j]+1; w[j]=1.;
        }
        for(int j=0;j<K;j++){
            int base=PRIMARY+3*j;
            if(surface[base]==0.)continue;
            for(int k=0;k<3;k++,n++){
                slot[n]=base+k;
                parent[n]=k?n-1:10*j+8;
            }
            tip[points]=n-1;
            gi[points]=daughter+2*(K*c+j);
            pip[points]=gi[points]+1;
            w[points]=surface[base+2]/(surface[base+2]+surface[10*(j+1)]);
            denom+=w[points++];
        }
        if(n==PRIMARY){
            int rc=membrane_step(1,10,sub,p,tab,tab4,tab12,weights,rest,config,
                                  expr+c,mean_atp+c,local,surface,span,y,stored,pool+2*c);
            if(rc)return rc;
            continue;
        }
        double area[SITES],dx[SITES],pop[SITES*NSPEC],site12[SITES],part12[SITES],part4[SITES];
        double m4[SITES][100],m12[SITES][16],mat[260];
        Tree tree12,tree4;
        table(tab,260,mean_atp[c],mat);
        for(int i=0;i<n;i++){
            int k=slot[i];
            for(int s=0;s<NSPEC;s++)pop[i*NSPEC+s]=stored[k*NSPEC+s];
            area[i]=surface[k]; dx[i]=span[k];
            const double *u=local+2*k;
            table(tab4,100,u[0],m4[i]);
            table(tab12,16,u[1]+.01*u[0],m12[i]);
            part12[i]=i?fraction/.6:(1.-fraction)/.4;
            site12[i]=area[i]*part12[i];
            part4[i]=1.;
        }
        for(int j=1;j<points;j++){
            int i=tip[j];
            double *a=pop+i*NSPEC+4, amount=0.;
            for(int s=0;s<10;s++)amount+=a[s];
            double open=(a[4]+a[5])/amount;
            part12[i]*=1.+capture*(*gi[j])/(.25+*gi[j]);
            part4[i]*=1.+capture*open/(.05+open);
        }
        if(d12>0)branch_factor(&tree12,n,parent,area,dx,part12,d12*h);
        if(d4>0)branch_factor(&tree4,n,parent,area,dx,part4,d4*h);
        double f=pow(clip(expr[c],0.,1.),p->p),floorq=pow(p->q,p->h);
        for(int step=0;step<sub;step++){
            double oldR[POINTS],oldRA[POINTS],gq=y[23],flux=dot(y+10,weights+10,12);
            for(int j=0;j<points;j++){
                double *a=pop+tip[j]*NSPEC;
                oldR[j]=a[0]; oldRA[j]=a[1];
            }
            for(int i=0;i<n;i++){
                double *a=pop+i*NSPEC;
                flux+=dot(a+4,weights,10);
                apply(a,4,m12[i]); apply(a+4,10,m4[i]);
            }
            if(d12>0)diffuse(&tree12,n,parent,pop,4);
            if(d4>0)diffuse(&tree4,n,parent,pop+4,10);
            if(r12>0)cycle(pop,4,n,site12,rest+32,pool+2*c,h*r12,reserve);
            if(r4>0)cycle(pop+4,10,n,area,rest,pool+2*c+1,h*r4,reserve);
            apply(y+10,12,mat+100); apply(y+22,4,mat+244);
            flux+=dot(y+10,weights+10,12);
            for(int i=0;i<n;i++)flux+=dot(pop+i*NSPEC+4,weights,10);
            double G[POINTS],raw[POINTS],sum=0.,total=0.;
            for(int j=0;j<points;j++){
                double *a=pop+tip[j]*NSPEC;
                double ra=oldRA[j]+a[1],r=oldR[j]+a[0];
                double kg=p->kgi*expr[c]*ra*.5/area[tip[j]];
                double eq=kg/(1.+kg);
                double next=eq+(*gi[j]-eq)*exp(-h*(1.+kg));
                G[j]=.5*(next+*gi[j]); *gi[j]=next;
                raw[j]=G[j]*(floorq+pow(clip(ra/(r+ra),0.,1.),p->h));
                sum+=w[j]*G[j]; total+=w[j]*raw[j];
            }
            double mean=sum/denom,scale=total>0.?sum/total:0.,ca=x[2];
            for(int z=0;z<50/sub;z++){
                double dy[6],half[6];
                ca_rhs(dy,x,.5*(gq+y[23]),mean,.5*flux,weights[34]);
                for(int j=0;j<6;j++)half[j]=x[j]+.05*dy[j];
                ca_rhs(dy,half,.5*(gq+y[23]),mean,.5*flux,weights[34]);
                for(int j=0;j<6;j++)x[j]+=.1*dy[j];
            }
            ca=.5*(ca+x[2]);
            double act=p->pi3k*(.7+.3*hill(ca,.3)),oldI=y[81];
            y[81]=mean+(oldI-mean)*exp(-h/60.);
            double loss=.1*(.2+.5*(oldI+y[81]));
            for(int j=0;j<points;j++){
                double prod=act*((1.-f)*G[j]+f*scale*raw[j]);
                double eq=prod/(prod+loss);
                *pip[j]=eq+(*pip[j]-eq)*exp(-h*(prod+loss));
            }
            if(!isfinite(x[2]) || x[2]<=0. || !isfinite(y[81]))return 2;
        }
        for(int i=0;i<n;i++)for(int s=0;s<NSPEC;s++)
            stored[slot[i]*NSPEC+s]=pop[i*NSPEC+s];
    }
    return 0;
}
