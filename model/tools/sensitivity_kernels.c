/* Fast sensitivity checks for the v0.6.0 six-tip morphology model.
   Build as a shared C99 library. The Python caller supplies kinetic tables,
   initial states, calcium coefficients, inputs, and independent noise. */
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define K 6
#define C 7
#define NS 2048
#define S 0.5
#define DT 5.
#define M (DT/60.)
#define PI 3.141592653589793

typedef struct {
    double h,q,p,koff,des,kgi,pi3k,noise,vproc,kpol,adp,L,vext,turn,angular,ka,
           total,tau,e12,eA,KA,rep,kappa,vret,V73,kado,Vadp;
} Params;

static double clip(double x,double lo,double hi){return x<lo?lo:(x>hi?hi:x);}
static double sq(double x){return x*x;}
static double hill(double x, double k){return x*x/(x*x+k*k);}

/* Linear interpolation in log dose, with a separate zero-input matrix. */
static void table(const double *a,int n,double dose,double *out) {
    double u = dose <= 1e-12 ? 0. : clip(1.+(log10(dose)+12.)*((NS-2)/15.),1.,NS-1.000000001);
    int j=(int)u;
    double w=u-j;
    a+=j*n;
    for(int k=0;k<n;k++)out[k]=a[k]+w*(a[k+n]-a[k]);
}

static void apply(double *p,int n,const double *mat) {
    double y[12];
    for(int j=0;j<n;j++)y[j]=p[0]*mat[j];
    for(int i=1;i<n;i++)
        for(int j=0;j<n;j++)y[j]+=p[i]*mat[i*n+j];
    for(int j=0;j<n;j++)p[j]=y[j];
}

static double dot(const double *a,const double *b,int n){
    double s=0;
    for(int j=0;j<n;j++)s+=a[j]*b[j];
    return s;
}

/* y[0:32] original calcium block, y[32:81] 7 receptors/Gi/PIP3/cAMP,
   then inhibitor, Akt, MLC, z, mRNA, proTNF, s4. TNF is supplied externally. */
typedef struct {
 double pos[2],ell[K],phi[K],theta,y[88],e12,eA,e4;
 int ph;
} Cell;
typedef struct {
 double a,b,n,t,gx,gy,nx,ny;
} Input;
static void ca_rhs(double *d,const double *x, double ra,double gi,double flux,double leak) {
    double g=x[0],ip=x[1],ca=x[2],er=x[3],h=x[4],s=x[5];
    double mh=ip/(ip+.13)*ca/(ca+.08234)*h;
    double rel=(2.570261249783077*mh*mh*mh+.11)*(er-ca)-1.9831625500628633*hill(ca,.1);
    d[0]=.716294947131999*ra*(1.-g)-g;
    d[1]=3.139379306571458*(g+3.*gi)*ca/(ca+.3)-.1795008432907212*(ip-.01);
    d[2]=rel+flux+.2576514130907075*s+leak-1.0279648409808908*hill(ca,.3);
    d[3]=-rel*.050111604006795596/.185;
    d[4]=.9323347503986368*(1.049*(ip+.13)/(ip+.9434)*(1.-h)-ca*h);
    d[5]=(16./(16.+sq(er*er))-s)/20.;
}

static void advance(Cell *c,const Params *p,const double *tab,const double *tab12,
                    const double *weights,const Input *in,double tnfr) {
    double mat[260],m12[C][16],caTarget[C],loc[C],G[C],mean,raw[C];
    double *y=c->y,*x=y+26;
    double length=0,weighted=0,tipfrac=c->ph==0?.85:c->ph==1?.72:.60;
    for(int j=0;j<K;j++){length+=c->ell[j];weighted+=c->ell[j]*in[j+1].a;}
    table(tab,260,.4*in[0].a+.6*weighted/length,mat);
    for(int j=0;j<C;j++){
        table(tab12,16,in[j].b+.01*in[j].a,m12[j]);
        loc[j]=c->e12*(j==0?(1.-tipfrac)/.4:tipfrac/.6);
        caTarget[j]=.1+c->eA*in[j].n/(in[j].n+p->KA);
    }
    double f=pow(clip(c->e12,0.,1.),p->p),qfloor=pow(p->q,p->h);
    for(int k=0;k<(int)(DT/S);k++){
        double gq=y[23],j4=dot(y,weights,10),j7=dot(y+10,weights+10,12);
        apply(y,10,mat);
        apply(y+10,12,mat+100);
        apply(y+22,4,mat+244);
        double mid_flux=.5*((j4+dot(y,weights,10))*c->e4*y[87]+j7+dot(y+10,weights+10,12));
        double O7=dot(y+10,weights+22,12);
        mean=0;
        double total=0;
        for(int j=0;j<C;j++){
            double *a=y+32+7*j;
            double r=a[0],ra=a[1];
            apply(a,4,m12[j]);
            r+=a[0];ra+=a[1];
            double kg=p->kgi*loc[j]*ra*.5;
            double eq=kg/(1.+kg);
            double next=eq+(a[4]-eq)*exp(-S*(1.+kg));
            G[j]=.5*(next+a[4]);
            a[4]=next;
            mean+=G[j];
            raw[j]=G[j]*(qfloor+pow(clip(ra/(r+ra),0.,1.),p->h));
            total+=raw[j];
        }
        double scale=total>0.?mean/total:0.;
        mean/=C;
        double ca=x[2];
        for(int z=0;z<5;z++){
            double dy[6],half[6];
            ca_rhs(dy,x,.5*(gq+y[23]),mean,mid_flux,weights[34]);
            for(int j=0;j<6;j++)half[j]=x[j]+.05*dy[j];
            ca_rhs(dy,half,.5*(gq+y[23]),mean,mid_flux,weights[34]);
            for(int j=0;j<6;j++)x[j]+=.1*dy[j];
        }
        ca=.5*(ca+x[2]);
        double act=p->pi3k*(.7+.3*hill(ca,.3)),oldI=y[81],pip=0;
        y[81]=mean+(oldI-mean)*exp(-S/60.);
        double loss=.1*(.2+.5*(oldI+y[81]));
        for(int j=0;j<C;j++){
            double *a=y+32+7*j;
            double prod=act*((1.-f)*G[j]+f*scale*raw[j]);
            double eq=prod/(prod+loss);
            a[5]=eq+(a[5]-eq)*exp(-S*(prod+loss));
            eq=caTarget[j]*(1.-.8*G[j]);
            a[6]=eq+(a[6]-eq)*exp(-S*.1);
            pip+=a[5];
        }
        pip/=C;
        y[82]+=S*(.02*pip*(1-y[82])-.005*y[82]);
        y[83]+=(hill(ca,.06)-y[83])*(1.-exp(-S/10.));
        double stim=ca<.08?0.:hill(ca-.08,.05);
        y[84]+=S*(stim+5*O7+.5*tnfr-y[84])/600.;
        y[87]+=S*(1.+2.*clip(hill(y[84],.3)+tnfr,0.,1.)-y[87])/10800.;
    }
}

static Input wall_input(double x,double y,const double *field){
    double u=clip(x/5.,0.,119.999999),v=clip(y/5.,0.,79.999999);
    int i=(int)u,j=(int)v;
    u-=i;v-=j;
    const double *a=field+(i*81+j)*8;
    double values[8];
    for(int k=0;k<8;k++)
        values[k]=(1-u)*((1-v)*a[k]+v*a[k+8])+u*((1-v)*a[k+648]+v*a[k+656]);
    return (Input){values[0],values[1],values[2],values[3],values[4],values[5],values[6],values[7]};
}

static Input source(double x,double y,double adp){
    double r=sqrt(x*x+y*y),d=r<1.?1.:r;
    double a=100.*exp(-(d-1.)/200.)/d;
    double slope=r>1.?-(adp+.01)*a*(1./d+.005)/d:0.;
    return (Input){a,a*adp,0.,0.,slope*x,slope*y,0.,0.};
}

static void transition(Cell *c,const Params *p,double tnfr,const double *u) {
    double t12[]={1.,.7,p->e12}, ta[]={.05,.3,p->eA}, t4[]={1.,1.3,1.6};
    int ph=c->ph;
    double f=1.-exp(-DT/43200.);
    c->e12+=f*(t12[ph]*(1.-.5*tnfr)-c->e12);
    c->eA+=f*(ta[ph]-c->eA);
    c->e4+=f*(t4[ph]-c->e4);
    double sr=hill(c->y[84],.2),ra=hill(c->y[84],.5);
    if(ph==0&&u[0]<1.-exp(-DT*sr/1200.))c->ph=1;
    if(ph==2&&u[0]<1.-exp(-DT*(1.-ra)/14400.))c->ph=1;
    if(ph==1){
        double sum=ra/3600.+(1.-sr)/7200.;
        if(u[0]<1.-exp(-DT*sum))c->ph=u[1]<ra/(3600.*sum)?2:0;
    }
}

static void extensions(Cell *c,const Params *p,Input *in,const double *rng,double *next,double *ci) {
    double *y=c->y;
    double ell0[]={25.,12.,5.},sd[]={3.,3.,1.5},lmax[]={60.,40.,12.};
    double change[K],cs=0.,sn=0.,length=0.,pm=0.,cm=0.;
    for(int j=0;j<K;j++){
        cs+=cos(c->phi[j]);sn+=sin(c->phi[j]);
    }
    int ph=c->ph;
    for(int j=0;j<K;j++){
        double *a=y+39+7*j;
        double sa=a[5]/(a[5]+p->ka),sr=a[6]>.1?1.-.1/a[6]:0.;
        double l=c->ell[j],phi=c->phi[j];
        l+=M*(p->vext*sa-p->vret*sr)+(ell0[ph]-l)*DT/p->tau+sd[ph]*sqrt(2.*DT/p->tau)*rng[j];
        c->ell[j]=clip(l,2.,lmax[ph]);
        length+=c->ell[j];
        double csj=cos(phi),snj=sin(phi);
        Input a1=in[j+1];
        double g=sqrt(sq(a1.gx)+sq(a1.gy)),n=sqrt(sq(a1.nx)+sq(a1.ny));
        double aturn=g>1e-12?(a1.gy*csj-a1.gx*snj)/g:0.;
        double rturn=n>1e-12?(a1.ny*csj-a1.nx*snj)/n:0.;
        change[j]=M*(p->turn*(sa*aturn-sr*rturn)+.3*(snj*cs-csj*sn)/K)+p->angular*sqrt(M)*rng[K+j];
        pm+=a[5];cm+=a[6];
    }
    double factor=clip(K*ell0[ph]*p->total/length,0.,1.),dir[2]={0.,0.},offset[2]={0.,0.};
    pm/=K;cm/=K;
    for(int j=0;j<K;j++){
        double *a=y+39+7*j;
        c->ell[j]*=factor;
        c->phi[j]+=change[j];
        double u[2]={cos(c->phi[j]),sin(c->phi[j])};
        double pol=(a[5]-pm)/(pm+p->noise)-p->rep*(a[6]-cm)/(cm+.05);
        for(int l=0;l<2;l++){
            dir[l]+=pol*u[l]/K;
            offset[l]+=c->ell[j]*u[l]/K;
        }
    }
    double mag=sqrt(sq(dir[0])+sq(dir[1])),idx=tanh(p->kappa*mag);
    double gain=mag>1e-12?idx/mag:0.,rs=sqrt(1.-idx*idx);
    double speed=(2.+4.*y[82])*(.5+.5*y[83]/.64);
    double motility[]={0.,.25,1.};
    *ci=-gain*dir[0];
    for(int l=0;l<2;l++){
        double walk=gain*dir[l]+rs*(l==0?cos(c->theta):sin(c->theta));
        next[l]=c->pos[l]+M*(motility[ph]*speed*walk+(ph==1?.05*offset[l]:0.));
    }
    c->theta+=sqrt(2*DT/300.)*rng[12];
}

static void push(double pos[][2],int n,const double *obst){
    for(int i=0;i<n;i++){
        for(int j=0;j<60;j++){
            double x=pos[i][0]-obst[3*j],y=pos[i][1]-obst[3*j+1],r=obst[3*j+2]+5.;
            double d=x*x+y*y;
            if(d<r*r){
                double f=r/sqrt(d+1e-24)-1.;
                pos[i][0]+=f*x;pos[i][1]+=f*y;
            }
        }
        pos[i][0]=clip(pos[i][0],5.,595.);pos[i][1]=clip(pos[i][1],5.,395.);
    }
    for(int round=0;round<3;round++){
        double shift[40][2]={{0.}};
        int collisions=0;
        for(int i=0;i<n;i++)for(int j=0;j<i;j++){
            double x=pos[i][0]-pos[j][0],y=pos[i][1]-pos[j][1],r=x*x+y*y;
            if(r<100.){
                double f=5./sqrt(r+1e-24)-.5;
                shift[i][0]+=f*x;shift[j][0]-=f*x;
                shift[i][1]+=f*y;shift[j][1]-=f*y;
                collisions++;
            }
        }
        if(!collisions)break;
        for(int i=0;i<n;i++)for(int l=0;l<2;l++)pos[i][l]+=shift[i][l];
    }
}

static void move(Cell *c,const double *pos,const double *obst,const double *noise){
    for(int j=0;j<K;j++){
        double dx=c->ell[j]*cos(c->phi[j]),dy=c->ell[j]*sin(c->phi[j]);
        if(c->ph!=2){
            dx+=c->pos[0]-pos[0];dy+=c->pos[1]-pos[1];
            c->ell[j]=clip(sqrt(dx*dx+dy*dy),2.,1000.);
            c->phi[j]=atan2(dy,dx);
        }
        double x=pos[0]+c->ell[j]*cos(c->phi[j]),y=pos[1]+c->ell[j]*sin(c->phi[j]),pen=0.;
        for(int k=0;k<60;k++){
            double r2=sq(x-obst[3*k])+sq(y-obst[3*k+1]),r=obst[3*k+2];
            if(r2<r*r&&r-sqrt(r2)>pen)pen=r-sqrt(r2);
        }
        if(pen>0.){
            c->ell[j]=clip(c->ell[j]-pen-1.,2.,1000.);
            c->phi[j]+=noise[j]>.5?.3:-.3;
        }
        double u=cos(c->phi[j]),v=sin(c->phi[j]);
        double lx=(u<0?.5-pos[0]:599.5-pos[0])/u;
        double ly=(v<0?.5-pos[1]:399.5-pos[1])/v;
        double cap=lx<ly?lx:ly;
        if(c->ell[j]>cap)c->ell[j]=cap<2.?2.:cap;
    }
    c->pos[0]=pos[0];c->pos[1]=pos[1];
}

/* field indexed at 120 s intervals. The Python preprocessing supplies
   frame zero at t=0. Subsequent frames are nearest, at least frame 1. */
API int simulate(int wall,int n,int steps,const Params *p,const double *tab,
                 const double *tab12,const double *weights,const double *rest,
                 const double *initial,const double *random,const double *field,
                 const double *obst,double *result) {
    if(n<1||n>40||steps>(wall?2160:360))return 1;
    Cell cells[40];
    double next[40][2],ci[40];
    for(int i=0;i<n;i++){
        Cell *c=cells+i;
        const double *r=initial+15*i;
        c->pos[0]=r[0];c->pos[1]=r[1];c->theta=r[2];
        for(int j=0;j<K;j++){c->ell[j]=r[3+j];c->phi[j]=r[9+j];}
        for(int j=0;j<88;j++)c->y[j]=rest[j];
        c->ph=wall?2:0;c->e12=wall?p->e12:1.;c->eA=wall?p->eA:.05;c->e4=wall?1.6:1.;
    }
    for(int t=0;t<steps;t++){
        int index=t==0?0:t<24?1:(t+12)/24;
        for(int i=0;i<n;i++){
            Cell *c=cells+i;
            Input in[C];
            for(int j=0;j<C;j++){
                double x=c->pos[0],y=c->pos[1];
                if(j>0){x+=c->ell[j-1]*cos(c->phi[j-1]);y+=c->ell[j-1]*sin(c->phi[j-1]);}
                in[j]=wall?wall_input(x,y,field+index*121*81*8):source(x,y,p->adp);
            }
            const double *rng=random+21*(t*n+i);
            double tnfr=in[0].t/(in[0].t+.1);
            advance(c,p,tab,tab12,weights,in,tnfr);
            if(wall)transition(c,p,tnfr,rng+13);
            extensions(c,p,in,rng,next[i],ci+i);
            if(!isfinite(c->y[28])||!isfinite(ci[i]))return 2;
        }
        if(wall)push(next,n,obst);
        for(int i=0;i<n;i++){
            Cell *c=cells+i;
            if(wall)move(c,next[i],obst,random+21*(t*n+i)+15);
            double best=1e8;
            for(int j=0;j<K;j++){
                double x=c->pos[0]+c->ell[j]*cos(c->phi[j]),y=c->pos[1]+c->ell[j]*sin(c->phi[j]);
                if(x*x+y*y<best)best=x*x+y*y;
            }
            double *r=result+3*(t*n+i);
            r[0]=wall?initial[15*i]-c->pos[0]:sqrt(best);
            r[1]=ci[i];r[2]=c->y[28];
        }
    }
    return 0;
}
