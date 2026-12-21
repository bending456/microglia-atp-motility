/* Receptor counts on a deforming six-branch tree.  No arm order,
   source coordinate, target position or leader flag enters signaling. */
#include "hierarchy_expression.c"

#define MAXB 20
#define MAXN (1 + K*MAXB)
#define NSPEC 14

/* Backward Euler matrix I - h L on a tree. Edge i joins i to parent[i].
   L acts on columns of counts. Factor once per outer step and species. */
typedef struct {
    double piv[MAXN], from_parent[MAXN], up[MAXN];
} Tree;

static void factor(Tree *m,int n,const int *parent,const double *area,
                   const double *dx,const double *part,double Dh) {
    for(int i=0;i<n;i++)m->piv[i]=1.;
    for(int i=1;i<n;i++){
        int j=parent[i];
        double width=area[i]/dx[i];
        double g=2.*Dh*width/(dx[i]/part[i]+dx[j]/part[j]);
        double a=g/(area[j]*part[j]), b=g/(area[i]*part[i]);
        m->from_parent[i]=a; m->up[i]=b;
        m->piv[j]+=a; m->piv[i]+=b;
    }
    for(int i=n-1;i>0;i--){
        m->up[i]/=m->piv[i];
        m->piv[parent[i]]-=m->up[i]*m->from_parent[i];
    }
}

static void diffuse(const Tree *m,int n,const int *parent,double *pop,int states){
    for(int i=n-1;i>0;i--){
        double *a=pop+parent[i]*NSPEC,*b=pop+i*NSPEC;
        for(int s=0;s<states;s++)a[s]+=m->up[i]*b[s];
    }
    for(int s=0;s<states;s++)pop[s]/=m->piv[0];
    for(int i=1;i<n;i++){
        double *a=pop+parent[i]*NSPEC,*b=pop+i*NSPEC;
        for(int s=0;s<states;s++)b[s]=(b[s]+m->from_parent[i]*a[s])/m->piv[i];
    }
}

/* Endocytosis returns every surface state to one finite intracellular
   pool per receptor. Recycled molecules re-enter with resting probabilities.
   Solve surface + internal exchange together, preserving their total. */
static void cycle(double *pop,int states,int n,const double *site,
                  const double *rest,double *pool,double rate,double reserve){
    double total=*pool, z=0.;
    for(int i=0;i<n;i++){
        z+=site[i];
        for(int s=0;s<states;s++)total+=pop[i*NSPEC+s];
    }
    *pool=(*pool+rate*total)/(1.+rate*(1.+z/reserve));
    for(int i=0;i<n;i++){
        double incoming=rate*site[i]*(*pool)/reserve;
        for(int s=0;s<states;s++){
            double *x=&pop[i*NSPEC+s];
            *x=(*x+incoming*rest[s])/(1.+rate);
        }
    }
}

/* Geometry, activity and ligand are held at the start of the 5 s macrostep.
   State vector 88 retains the original whole-cell calcium and Gi/PIP3 layout.
   Surface and intracellular counts, not the legacy receptor slots, persist. */
API int membrane_step(int cells,int bins,int sub,const Params *p,const double *tab,
    const double *tab4,const double *tab12,const double *weights,const double *rest,
    const double *config,const double *expr,const double *mean_atp,const double *ligand,
    const double *areas,const double *lengths,double *Y,double *population,double *pool){
    if(bins<2 || bins>MAXB || sub<1 || 50%sub) return 1;
    const int n=1+K*bins;
    const double h=DT/sub, d12=config[0], d4=config[1], capture=config[2],
        r12=config[3], r4=config[4], reserve=config[5], fraction=config[6];
    int parent[MAXN];
    for(int i=1;i<n;i++)parent[i]=((i-1)%bins)?i-1:0;
    for(int c=0;c<cells;c++){
        double *y=Y+88*c,*x=y+26,*pop=population+n*NSPEC*c;
        const double *area=areas+n*c,*dx=lengths+n*c;
        double m4[MAXN][100],m12[MAXN][16],mat[260];
        double site12[MAXN],part12[MAXN],part4[MAXN];
        Tree tree12,tree4;
        table(tab,260,mean_atp[c],mat);
        for(int i=0;i<n;i++){
            const double *u=ligand+2*(n*c+i);
            table(tab4,100,u[0],m4[i]);
            table(tab12,16,u[1]+.01*u[0],m12[i]);
            part12[i]=i?fraction/.6:(1.-fraction)/.4;
            site12[i]=area[i]*part12[i];
            part4[i]=1.;
            if(i && i%bins==0){
                double gi=y[36+7*(i/bins)];
                double *a=pop+i*NSPEC+4, amount=0.;
                for(int s=0;s<10;s++)amount+=a[s];
                double open=(a[4]+a[5])/amount;
                part12[i]*=1.+capture*gi/(.25+gi);
                part4[i]*=1.+capture*open/(.05+open);
            }
        }
        if(d12>0)factor(&tree12,n,parent,area,dx,part12,d12*h);
        if(d4>0)factor(&tree4,n,parent,area,dx,part4,d4*h);
        double f=pow(clip(expr[c],0.,1.),p->p), floorq=pow(p->q,p->h);
        for(int step=0;step<sub;step++){
            double oldR[C],oldRA[C],gq=y[23],flux=dot(y+10,weights+10,12);
            for(int j=0;j<C;j++){
                double *a=pop+j*bins*NSPEC;
                oldR[j]=a[0]; oldRA[j]=a[1];
            }
            for(int i=0;i<n;i++){
                double *a=pop+i*NSPEC;
                flux+=dot(a+4,weights,10);
                apply(a,4,m12[i]);
                apply(a+4,10,m4[i]);
            }
            if(d12>0)diffuse(&tree12,n,parent,pop,4);
            if(d4>0)diffuse(&tree4,n,parent,pop+4,10);
            if(r12>0)cycle(pop,4,n,site12,rest+32,pool+2*c,h*r12,reserve);
            if(r4>0)cycle(pop+4,10,n,area,rest,pool+2*c+1,h*r4,reserve);
            apply(y+10,12,mat+100);
            apply(y+22,4,mat+244);
            flux+=dot(y+10,weights+10,12);
            for(int i=0;i<n;i++)flux+=dot(pop+i*NSPEC+4,weights,10);
            double G[C],raw[C],sum=0.,total=0.;
            for(int j=0;j<C;j++){
                double *a=pop+j*bins*NSPEC,*v=y+32+7*j;
                double ra=oldRA[j]+a[1], r=oldR[j]+a[0];
                double kg=p->kgi*expr[c]*ra*.5/area[j*bins];
                double eq=kg/(1.+kg);
                double next=eq+(v[4]-eq)*exp(-h*(1.+kg));
                G[j]=.5*(next+v[4]); v[4]=next;
                sum+=G[j];
                raw[j]=G[j]*(floorq+pow(clip(ra/(r+ra),0.,1.),p->h));
                total+=raw[j];
            }
            double mean=sum/C, scale=total>0.?sum/total:0., ca=x[2];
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
            for(int j=0;j<C;j++){
                double *v=y+32+7*j;
                double prod=act*((1.-f)*G[j]+f*scale*raw[j]);
                double eq=prod/(prod+loss);
                v[5]=eq+(v[5]-eq)*exp(-h*(prod+loss));
            }
            if(!isfinite(x[2]) || x[2]<=0. || !isfinite(y[81]))return 2;
        }
    }
    return 0;
}
