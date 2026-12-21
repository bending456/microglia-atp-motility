/* Secondary shafts in eight-cell preparations. Each accepted motion is
   certified over continuous time, not just at the two stored configurations.
   Parents follow a straight tip chord and daughter lengths interpolate
   linearly while the junction and daughter axis co-rotate with the parent. */
#include <math.h>
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define K 6
#define N 48
#define R 5.
#define EPS 1.e-8
#define MIN_D 1.e-7
typedef struct {double x,y;} V;
static inline V add(V p,V q){return (V){p.x+q.x,p.y+q.y};}
static inline V sub(V p,V q){return (V){p.x-q.x,p.y-q.y};}
static inline V mul(V p,double a){return (V){p.x*a,p.y*a};}
static inline double dot(V p,V q){return p.x*q.x+p.y*q.y;}
static inline double sq(V p){return dot(p,p);}
static inline double len(V p){return sqrt(sq(p));}
static inline V rot(V p,V z){return (V){p.x*z.x-p.y*z.y,p.x*z.y+p.y*z.x};}
static inline double unit(double x){return fmax(0.,fmin(1.,x));}
static inline V base(V p){return mul(p,.75+1.25/len(p));}
static inline V tip(V p,V z,double d){return add(base(p),mul(rot(p,z),d/len(p)));}
static inline V nearest(V p,V q,V r){
    V delta=sub(r,q);
    double norm=sq(delta);
    return norm==0.?q:add(q,mul(delta,unit(dot(sub(p,q),delta)/norm)));
}

/* The bounding box includes both endpoints at both times plus a certified
   interpolation error for the two curved endpoint paths. */
typedef struct {V a,b,c,d;double pad,x0,x1,y0,y1;} Sweep;
static inline Sweep sweep(V a,V b,V c,V d,double pad){
    return (Sweep){a,b,c,d,pad,
        fmin(fmin(a.x,b.x),fmin(c.x,d.x))-pad,
        fmax(fmax(a.x,b.x),fmax(c.x,d.x))+pad,
        fmin(fmin(a.y,b.y),fmin(c.y,d.y))-pad,
        fmax(fmax(a.y,b.y),fmax(c.y,d.y))+pad};
}
static inline int separates(const Sweep *x,const Sweep *y,V m){
    if(sq(m)==0.)return 0;
    double low=fmin(fmin(dot(x->a,m),dot(x->b,m)),fmin(dot(x->c,m),dot(x->d,m)));
    double high=fmax(fmax(dot(y->a,m),dot(y->b,m)),fmax(dot(y->c,m),dot(y->d,m)));
    return low-high>(x->pad+y->pad+EPS)*len(m);
}
static inline int overlap(const Sweep *x,const Sweep *y){
    if(x->x0>y->x1+EPS || x->x1<y->x0-EPS ||
       x->y0>y->y1+EPS || x->y1<y->y0-EPS)return 0;
    /* A separating normal from the nearest initial points. Check all
       projections explicitly, so even an initially crossed pair fails. */
    V m=sub(x->a,nearest(x->a,y->a,y->b));
    V w=sub(x->b,nearest(x->b,y->a,y->b));if(sq(w)<sq(m))m=w;
    w=sub(nearest(y->a,x->a,x->b),y->a);if(sq(w)<sq(m))m=w;
    w=sub(nearest(y->b,x->a,x->b),y->b);if(sq(w)<sq(m))m=w;
    if(sq(m)<EPS*EPS)return 1;
    if(separates(x,y,m))return 0;
    /* Near an interior projection the difference of two close points can
       lose the normal direction. Test full-length normals with the same
       clearance margin and bounds on both entire sweeps. */
    if(sq(m)<1.e-8){
        V a={x->a.y-x->b.y,x->b.x-x->a.x},b={y->a.y-y->b.y,y->b.x-y->a.x};
        if(separates(x,y,a)||separates(y,x,a)||separates(x,y,b)||separates(y,x,b))return 0;
    }
    return 1;
}

/* For u = p/|p| and p linear in time, |u'| <= q and |u''| <= 3q².
   Endpoint interpolation error is bounded by max |endpoint''| / 8.
   This also encloses the swept interior by convexity. */
static Sweep daughter(V s,V p,V next,double d,double goal,V z){
    V zero={0.,0.};
    double q=len(sub(next,p))/len(nearest(zero,p,next));
    double err=(3.*(1.25+fmax(d,goal))*q*q+2.*fabs(goal-d)*q)/8.;
    return sweep(add(s,base(p)),add(s,tip(p,z,d)),add(s,base(next)),
                 add(s,tip(next,z,goal)),err);
}

/* Bit 1 flags a daughter. Bit 2 flags a primary blocked by a daughter.
   Scan everything before changing any proposal, independent of index. */
static int scan(const V *s,const V *p,const V *next,const double *old,
                const double *d,const V *z,int *hit){
    Sweep primary[N],branch[N],body[8];
    int active[N],any=0;
    for(int j=0;j<8;j++)body[j]=sweep(s[j],s[j],s[j],s[j],R);
    for(int i=0;i<N;i++){
        V a=s[i/K];
        hit[i]=0;
        primary[i]=sweep(a,add(a,p[i]),a,add(a,next[i]),0.);
        active[i]=old[i]>0. || d[i]>0.;
        if(active[i])branch[i]=daughter(a,p[i],next[i],old[i],d[i],z[i]);
    }
    for(int i=0;i<N;i++)if(active[i]){
        /* The relative angle is fixed and non-collinear, so the incident
           parent and its own daughter share exactly their junction. */
        for(int j=0;j<8;j++)if(overlap(&branch[i],&body[j]))hit[i]|=1;
        for(int j=0;j<N;j++){
            if(i!=j && overlap(&branch[i],&primary[j])){hit[i]|=1;hit[j]|=2;}
            if(i<j && active[j] && overlap(&branch[i],&branch[j])){
                hit[i]|=1;hit[j]|=1;
            }
        }
        any|=hit[i];
    }
    return any;
}

/* A tip limit is a disk centered on the previous absolute daughter tip.
   Clip growth along the new axis before asking a primary to slow down.
   A disappearing daughter must still obey the limit on its final step. */
static void speed(V p,V *next,V z,double old,double *d,double step,int64_t *ev){
    if(old==0. && *d==0.)return;
    V orig=tip(p,z,old);
    if(len(sub(tip(*next,z,*d),orig))<=step+1.e-11)return;
    ev[3]++;
    for(int tries=0;;tries++){
        V last=sub(tip(*next,z,old),orig);
        if(len(sub(tip(*next,z,*d),orig))<=step+1.e-11)return;
        if(len(last)<=step && (*d>0. || old>step || tries>=10)){
            double diff=*d-old;
            V axis=mul(rot(*next,z),copysign(1./len(*next),diff));
            double b=dot(last,axis);
            double room=sqrt(fmax(0.,b*b+step*step-sq(last)))-b;
            *d=old+copysign(fmin(fabs(diff),fmax(0.,room)),diff);
            if(*d<MIN_D)*d=old==0.?0.:fmin(old,MIN_D);
            return;
        }
        *next=tries>=9?p:mul(add(p,*next),.5);
    }
}

/* Preserve primary-only Clear constraints by reducing each tip chord,
   never changing direction. If one retraction is blocked, scaling all
   motions in an over-budget cell back together is always feasible. */
static int limits(const V *p,V *next,const double *old,double *d,const V *z,
                  const double *caps,int check,int64_t *ev){
    for(int c=0;c<N;c+=K){
        double total=0.,before=0.,f=1.;
        for(int i=c;i<c+K;i++){
            if(!check)speed(p[i],&next[i],z[i],old[i],&d[i],caps[i]/12.,ev);
            if((old[i]>0. || d[i]>0.) &&
               len(sub(tip(next[i],z[i],d[i]),tip(p[i],z[i],old[i])))>caps[i]/12.+1.e-8)return 5;
            double l=len(p[i]),r=len(next[i]);
            double path=.75*r+1.25+d[i],prev=.75*l+1.25+old[i];
            if(path>60.+1.e-8)f=fmin(f,unit((60.-prev)/(path-prev)));
            before+=l+old[i];total+=r+d[i];
        }
        if(total>240.+1.e-8)f=fmin(f,unit((240.-before)/(total-before)));
        if(f<1.){
            if(check)return 6;
            /* Scale only expansions, preserving withdrawals even at the
               budget. Re-run speed and geometry checks on modified chords. */
            for(int i=c;i<c+K;i++){
                if(len(next[i])>len(p[i]))next[i]=add(p[i],mul(sub(next[i],p[i]),f));
                if(d[i]>old[i])d[i]=old[i]+(d[i]-old[i])*f;
                if(d[i]<MIN_D && old[i]==0.)d[i]=0.;
            }
            ev[4]++;
            return 1;
        }
    }
    return 0;
}

static int block(const V *s,const V *p,V *next,const double *old,double *d,
                 const double *theta,const double *caps,int check,int64_t *ev){
    V z[N];
    int hit[N],stage[N]={0},backs[N]={0},active=0;
    for(int i=0;i<N;i++){
        if(caps[i]<0. || old[i]<0. || old[i]>15. || d[i]<0. ||
           len(p[i])<R-1.e-7 || len(next[i])<R-1.e-7)return 2;
        if(!check){
            d[i]=fmin(15.,d[i]);
            if(d[i]<MIN_D)d[i]=0.;
        }
        if(d[i]>15. || (d[i]>0. && d[i]<EPS))return 3;
        z[i]=(V){cos(theta[i]),sin(theta[i])};
        if(d[i]>0. || old[i]>0.){
            if(fabs(z[i].y)<1.e-9)return 4;
            active=1;
        }
    }
    if(!active)return 0;
    for(int pass=0;pass<96;pass++){
        int err=limits(p,next,old,d,z,caps,check,ev);
        if(err==1)continue;
        if(err)return err;
        ev[6]++;
        if(!scan(s,p,next,old,d,z,hit))return 0;
        if(check)return 7;
        int changed=0;
        for(int i=0;i<N;i++)if(hit[i]&1){
            if(d[i]>old[i]){d[i]=old[i];changed=1;ev[0]++;}
            else if(!stage[i] && old[i]>0.){
                stage[i]=1;
                double prune=fmax(0.,old[i]-.2);
                if(prune<MIN_D)prune=0.;
                if(prune<d[i]){d[i]=prune;changed=1;ev[1]++;}
            }
        }
        if(changed)continue;
        for(int i=0;i<N;i++)if(hit[i] && sq(sub(next[i],p[i]))>0.){
            if(++backs[i]>=8){next[i]=p[i];ev[5]++;}
            else next[i]=mul(add(p[i],next[i]),.5);
            changed=1;ev[2]++;
        }
        if(!changed)return 8;
    }
    return 9;
}

API int guard(int n,int check,const V *s,const V *p,V *next,const double *old,
              double *d,const double *angle,const double *caps,int64_t *ev){
    for(int i=0;i<n;i++){
        int a=N*i;
        int err=block(s+8*i,p+a,next+a,old+a,d+a,angle+a,caps+a,check,ev);
        if(err)return err;
    }
    return 0;
}
