/* Continuous separation by supporting planes for moving disks and segments.
   Inputs in micrometres. No cue, phenotype or source information enters here. */
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define K 6
#define R 5.
#define PAD 0.0001
#define TINY 1.e-11
#define MAXCELLS 64
typedef struct {double x,y;} V;
static inline V add(V a,V b){return (V){a.x+b.x,a.y+b.y};}
static inline V sub(V a,V b){return (V){a.x-b.x,a.y-b.y};}
static inline V mul(V a,double x){return (V){a.x*x,a.y*x};}
static inline double dot(V a,V b){return a.x*b.x+a.y*b.y;}
static inline double sq(V a){return dot(a,a);}
static inline double mag(V a){return sqrt(sq(a));}
static inline double det(V a,V b){return a.x*b.y-a.y*b.x;}
static inline double pos(double x){return fmax(0.,x);}
static inline double clip(double x){return fmin(1.,pos(x));}
static inline V axis(V a){return mul(a,1./mag(a));}
/* Vector from the nearest point on [0,u] to p */
static inline V project(V p,V u){return sub(p,mul(u,clip(dot(p,u)/sq(u))));}

API int prepare_clear(int n,const V *s,const V *dir,double *len,int64_t *ev){
    for(int a=0;a<n*K;a++){
        if(len[a]<R) {len[a]=R;ev[0]++;}
        for(int j=0;j<n;j++) if(j!=a/K){
            V z=sub(s[j],s[a/K]);
            if(sq(z)<(2.*R-1.e-7)*(2.*R-1.e-7))return 1;
            double x=dot(z,dir[a]),h=det(z,dir[a]);
            if(x>0 && fabs(h)<R+PAD){
                double stop=x-sqrt(pos((R+PAD)*(R+PAD)-h*h));
                if(stop<len[a]){len[a]=fmax(R,stop);ev[1]++;}
            }
        }
    }
    for(int a=0;a<n*K;a++)for(int b=a+1;b<n*K;b++){
        V u=dir[a],v=dir[b],z=sub(s[b/K],s[a/K]);
        double d=det(u,v);
        if(a/K==b/K){
            if(sq(sub(u,v))<1.e-18)return 2;
            continue;
        }
        double t,w;
        if(fabs(d)<1.e-12){
            if(fabs(det(z,u))>PAD || dot(u,v)>=0. || dot(z,u)<=0.)continue;
            t=w=dot(z,u)*.5;
            if(len[a]+len[b]<2.*t-PAD)continue;
        }else{
            t=det(z,v)/d;w=det(z,u)/d;
            if(t<0 || w<0 || t>len[a]+PAD || w>len[b]+PAD)continue;
        }
        if(t<R-1.e-6 || w<R-1.e-6)continue; /* protected by the soma disk */
        if(t<=R+PAD && w<=R+PAD && mag(z)<2.*R+PAD)return 3;
        len[a]=fmax(R,fmin(len[a],t-0.01));
        len[b]=fmax(R,fmin(len[b],w-0.01));
        ev[2]++;
    }
    return 0;
}

/* A and B are shaft indices, or -(cell+1) for a disk. n points from B to A.
   gap is minimum signed clearance for rigid translation, ea,eb tip slack. */
typedef struct {int a,b;V n;double gap,ea,eb;} Pair;
typedef struct {V n;double slack;int prev;} Face;
static inline int body(int a){return a<0?-1-a:a/K;}
static inline void face(int i,V n,double slack,Face *f,int *count,int *head){
    f[*count]=(Face){n,pos(slack),head[i]};
    head[i]=(*count)++;
}
static inline V nearest(V z,V u,V v){
    /* z=A.root-B.root. Closest endpoints cover all disjoint 2-D segments. */
    V p=project(z,v), q=project(add(z,u),v);
    if(sq(q)<sq(p))p=q;
    q=mul(project(mul(z,-1.),u),-1.);
    if(sq(q)<sq(p))p=q;
    q=mul(project(sub(v,z),u),-1.);
    if(sq(q)<sq(p))p=q;
    return p;
}
static inline double disk_scale(V x,V d,double limit){
    double a=sq(d),b=dot(d,x),c=pos(limit*limit-sq(x));
    if(a+2*b<=c || a<1.e-28)return 1.;
    double v=sqrt(b*b+a*c);
    return clip((b>0.)? c/(v+b) : (v-b)/a);
}

/* Translation and tip adjustments are simultaneous in physical time.
   For both endpoints of every shaft pair, one separating normal valid
   before and after the step certifies the complete interpolated sweep. */
static int resolve(int n,V *s,const V *u,V *sn,V *un,const double *caps,
                   const double *budget,const double *lmax,int no,const double *obs,
                   double X,double Y,int64_t *ev, Pair *pairs,Face *faces){
    V ds[MAXCELLS],dir[MAXCELLS*K],delta[MAXCELLS*K];
    double r[MAXCELLS],span=0.,maxmove=0.,L[MAXCELLS*K];
    int np=0,nf=0,head[MAXCELLS*K];
    for(int i=0;i<n;i++){
        ds[i]=sub(sn[i],s[i]);r[i]=R;
        maxmove=fmax(maxmove,mag(ds[i]));
        for(int a=i*K;a<(i+1)*K;a++){
            L[a]=mag(u[a]);
            if(L[a]<R-1.e-7 || mag(ds[i])>caps[a]+1.e-7)return 4;
            dir[a]=mul(u[a],1./L[a]);r[i]=fmax(r[i],L[a]);
            delta[a]=sub(un[a],u[a]);
            span=fmax(span,caps[a]);
            head[a]=-1;
        }
    }
    double near=2.*span+2.*PAD;
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j){
        V z=sub(s[i],s[j]);double d=mag(z);
        if(d>r[i]+r[j]+near)continue;
        if(i<j && d<=2.*R+near)
            pairs[np++]=(Pair){-1-i,-1-j,axis(z),pos(d-2.*R),0.,0.};
        for(int a=i*K;a<(i+1)*K;a++){
            if(d>L[a]+r[j]+near)continue;
            V w=project(mul(z,-1.),u[a]);
            if(sq(w)<=(R+near)*(R+near)){
                V m=mul(axis(w),-1.);
                double gap=mag(w)-R;
                if(gap < -1.e-7)return 5;
                pairs[np++]=(Pair){a,-1-j,m,pos(gap),pos(dot(u[a],m)),0.};
            }
            if(i>=j)continue;
            for(int b=j*K;b<(j+1)*K;b++){
                if(d>L[a]+L[b]+near)continue;
                V p=nearest(z,u[a],u[b]);
                if(sq(p)>near*near)continue;
                if(sq(p)<1.e-20)return 6;
                V m=axis(p);
                double ma=dot(m,u[a]),mb=-dot(m,u[b]);
                double space=dot(m,z)+fmin(0.,ma)+fmin(0.,mb);
                /* Parallel endpoints can give a poorly conditioned normal.
                   Use a perpendicular to the supporting shaft in that case. */
                if(space<1.e-8){
                    double best=space;
                    V options[2]={dir[a],dir[b]};
                    for(int k=0;k<2;k++)for(int t=-1;t<=1;t+=2){
                        V c={t*options[k].y,-t*options[k].x};
                        double h=dot(c,z)+fmin(0.,dot(c,u[a]))-pos(dot(c,u[b]));
                        if(h>best){best=h;m=c;}
                    }
                    space=best; ma=dot(m,u[a]);mb=-dot(m,u[b]);
                    if(space<1.e-10)return 8;
                }
                /* Preserve a small numerical gap without demanding separation
                   larger than the given initial clearance. */
                pairs[np++]=(Pair){a,b,m,pos(space-PAD),pos(ma),pos(mb)};
            }
        }
    }
    /* Keep the translated old shafts feasible. Reduce closing translations
       only. A stationary layout is always a feasible fallback. */
    if(maxmove>0.)for(int it=0;it<=n+10;it++){
        int hit=0;
        for(int j=0;j<np;j++){
            Pair c=pairs[j];
            int a=body(c.a),b=body(c.b);
            double ta=dot(ds[a],c.n),tb=-dot(ds[b],c.n);
            if(c.gap+ta+tb>=-TINY)continue;
            double f=it>=9?0.:clip((c.gap+pos(ta)+pos(tb))/(pos(-ta)+pos(-tb)));
            if(ta<0.)ds[a]=mul(ds[a],f);
            if(tb<0.)ds[b]=mul(ds[b],f);
            hit++;ev[3]++;
        }
        if(!hit)break;
        if(it==n+10)return 9;
    }
    for(int j=0;j<np;j++){
        Pair c=pairs[j];
        double room=pos(c.gap+dot(c.n,sub(ds[body(c.a)],ds[body(c.b)])));
        if(c.a>=0 && c.b>=0)room*=.5;
        if(c.a>=0)face(c.a,c.n,room+c.ea,faces,&nf,head);
        if(c.b>=0)face(c.b,mul(c.n,-1.),room+c.eb,faces,&nf,head);
    }
    for(int a=0;a<n*K;a++){
        int i=a/K;
        face(a,dir[a],L[a]-R,faces,&nf,head);
        for(int b=a+1;b<(i+1)*K;b++){
            V t=sub(dir[a],dir[b]);
            if(sq(t)>4.*span*span/(R*R)+1.e-5)continue;
            if(sq(t)<1.e-22)return 10;
            V m=axis(t);
            face(a,m,dot(u[a],m)-PAD,faces,&nf,head);
            face(b,mul(m,-1.),-dot(u[b],m)-PAD,faces,&nf,head);
        }
        V base=add(add(s[i],ds[i]),u[a]);
        if(X>0.){
            face(a,(V){1.,0.},base.x-.5,faces,&nf,head);
            face(a,(V){-1.,0.},X-.5-base.x,faces,&nf,head);
            face(a,(V){0.,1.},base.y-.5,faces,&nf,head);
            face(a,(V){0.,-1.},Y-.5-base.y,faces,&nf,head);
        }
        for(int h=0;h<no;h++){
            V center={obs[h*3],obs[h*3+1]};
            V z=sub(center,s[i]);double bound=obs[h*3+2];
            if(sq(z)>(L[a]+bound+2.*span)*(L[a]+bound+2.*span))continue;
            V p=project(z,u[a]);
            if(sq(p)>(bound+2.*span)*(bound+2.*span))continue;
            V m=mul(axis(p),-1.);
            if(dot(m,sub(base,center))<bound-1.e-6)return 11;
            face(a,m,dot(m,sub(base,center))-bound,faces,&nf,head);
        }
    }
    for(int i=0;i<n;i++){
        sn[i]=add(s[i],ds[i]);
        double left=budget[i],growth=0.,sum=0.;
        for(int a=i*K;a<(i+1)*K;a++){
            V step=delta[a];
            /* Slide, never reflect. Final radial contraction enforces all faces,
               including where several support planes meet. */
            for(int it=0;it<4;it++){
                int hits=0;
                for(int k=head[a];k!=-1;k=faces[k].prev){
                    Face c=faces[k];double loss=-dot(c.n,step)-c.slack;
                    if(loss>TINY){step=add(step,mul(c.n,loss));hits++;}
                }
                if(!hits)break;
            }
            double f=1.;
            for(int k=head[a];k!=-1;k=faces[k].prev){
                Face c=faces[k];double v=-dot(c.n,step);
                if(v>c.slack+TINY)f=fmin(f,c.slack/v);
            }
            if(sq(step)>caps[a]*caps[a])f=fmin(f,caps[a]/mag(step));
            f=fmin(f,disk_scale(ds[i],step,caps[a]));
            f=fmin(f,disk_scale(u[a],step,fmax(L[a],lmax[i])));
            V w=mul(step,f);
            if(sq(sub(delta[a],w))>1.e-16)ev[4]++;
            delta[a]=w;
            double next=mag(add(u[a],w));
            growth+=pos(next-L[a]);sum+=L[a];
            left+=pos(L[a]-next);
        }
        /* If already over budget after a phenotype change permit no net increase. */
        left-=fmin(sum,budget[i]);
        double f=growth>0.?clip(left/growth):1.;
        for(int a=i*K;a<(i+1)*K;a++){
            V step=delta[a];
            if(mag(add(u[a],step))>L[a])step=mul(step,f);
            un[a]=add(u[a],step);
            if(mag(un[a])<R-1.e-7 || mag(add(ds[i],step))>caps[a]+1.e-7)return 12;
        }
    }
    ev[5]+=n*K;
    return 0;
}

API int advance_clear(int n,int count,V *s,V *u,V *sn,V *un,double *caps,
                      double *budget,double *lmax,int no,double *obs,double X,double Y,int64_t *ev){
    if(n<1 || n>MAXCELLS || count<1)return 13;
    size_t m=(size_t)n*(n-1)/2*(K+1)*(K+1);
    Pair *pairs=malloc((m+1)*sizeof(Pair));
    Face *faces=malloc((2*m+n*K*(no+K+5)+1)*sizeof(Face));
    if(!pairs || !faces){free(pairs);free(faces);return 14;}
    int err=0;
    for(int i=0;i<count && !err;i++){
        int a=i*n;
        err=resolve(n,s+a,u+a*K,sn+a,un+a*K,caps+a*K,budget+a,lmax+a,no,obs,X,Y,ev,pairs,faces);
    }
    free(pairs);free(faces);return err;
}
