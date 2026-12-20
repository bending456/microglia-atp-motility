"""Independent continuous collision tests on piecewise-linear endpoint trajectories."""
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


KINDS = ("own", "soma", "foreign", "cross", "order")
COUNTS = ("initial", "frames", "intervals", "between")
SOURCE = r"""
#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <stdint.h>

typedef struct { double x,y; } V;
typedef struct { V a,b; } Track;       /* at t=0,1 of one interval */
typedef struct { double x0,y0,x1,y1; } Box;
typedef struct { Track origin,tip; Box box; } Segment;
typedef struct { double c,b,a; } Poly; /* c + b t + a t^2 */
typedef struct { int64_t n[5][4]; double shortest,pair_depth,shaft_depth; } Totals;
enum { OWN, SOMA, FOREIGN, CROSS, ORDER };
static const double R=5., TOL=1e-7, EPS=1e-10;

static V sub(V a,V b) { return (V){a.x-b.x,a.y-b.y}; }
static double dot(V a,V b) { return a.x*b.x+a.y*b.y; }
static double det(V a,V b) { return a.x*b.y-a.y*b.x; }
static double norm2(V v) { return dot(v,v); }
static V at(Track u,double t) {
    return (V){u.a.x+t*(u.b.x-u.a.x),u.a.y+t*(u.b.y-u.a.y)};
}
static Track rel(Track u,Track v) { return (Track){sub(u.a,v.a),sub(u.b,v.b)}; }
static Box box(Track p) {
    return (Box){fmin(p.a.x,p.b.x),fmin(p.a.y,p.b.y),
                 fmax(p.a.x,p.b.x),fmax(p.a.y,p.b.y)};
}
static Box merge(Box a,Box b) {
    return (Box){fmin(a.x0,b.x0),fmin(a.y0,b.y0),fmax(a.x1,b.x1),fmax(a.y1,b.y1)};
}
static int near(Box a,Box b,double tol) {
    return a.x1+tol>=b.x0 && b.x1+tol>=a.x0 && a.y1+tol>=b.y0 && b.y1+tol>=a.y0;
}
/* Minimum squared distance to the origin along [a,b]. */
static double closest(V a,V b) {
    V d=sub(b,a);
    double den=norm2(d), proj=-dot(a,d);
    if (proj<=0.) return norm2(a);
    if (proj>=den) return norm2(b);
    double t=proj/den;
    return norm2((V){a.x+t*d.x,a.y+t*d.y});
}
static void record(Totals *s,int k,int i,int a,int b,int any) {
    int64_t *n=s->n[k];
    n[0]+=!i && a;
    n[1]+=(!i && a)+b;
    n[2]+=a||b||any;
    n[3]+=!a&&!b&&any;
}
static Poly orient(Track x,Track y) {
    V u=sub(x.b,x.a), v=sub(y.b,y.a);
    return (Poly){det(x.a,y.a),det(x.a,v)+det(u,y.a),det(u,v)};
}
static Poly product(Track x,Track y) {
    V u=sub(x.b,x.a), v=sub(y.b,y.a);
    return (Poly){dot(x.a,y.a),dot(x.a,v)+dot(u,y.a),dot(u,v)};
}
static double value(Poly q,double t) { return (q.a*t+q.b)*t+q.c; }
static double minimum(Poly q) {
    if (q.a>0 && q.b<0 && q.b>-2*q.a) return value(q,-q.b/(2*q.a));
    return fmin(q.c,value(q,1.));
}
/* Real roots strictly inside the step, ordered. Treat round-off at a double root
   conservatively. Frame endpoints are evaluated on their original coordinates. */
static int roots(Poly p,double *times) {
    if (p.a==0.) {
        if (p.b==0.) return 0;
        times[0]=-p.c/p.b;
        return times[0]>0. && times[0]<1.;
    }
    double b2=p.b*p.b, ac=4.*p.a*p.c, delta=b2-ac;
    if (delta < -16.*DBL_EPSILON*(b2+fabs(ac))) return 0;
    double d=-.5*(p.b+copysign(sqrt(fmax(delta,0.)),p.b));
    if (d==0.) return 0;
    double x=d/p.a,y=p.c/d;
    if (x>y) { double z=x; x=y; y=z; }
    int n=0;
    if (x>0. && x<1.) times[n++]=x;
    if (y>x && y>0. && y<1.) times[n++]=y;
    return n;
}
/* At a first contact of two initially disjoint finite segments at least one
   endpoint lies on the other segment, including collinear sliding. For a
   same-cell pair we require coincidence of the positive rays instead. */
static int collinear(Track x,Track y,int same) {
    Poly q=orient(x,y);
    if (fabs(q.c)+fabs(q.b)+fabs(q.a)<=EPS) {
        Poly p=product(y,same?x:(Track){sub(x.a,y.a),sub(x.b,y.b)});
        return minimum((Poly){-p.c,-p.b,-p.a}) <= (same?-EPS:EPS);
    }
    double ts[2];
    int n=roots(q,ts);
    for (int j=0;j<n;j++) {
        V u=at(x,ts[j]), v=at(y,ts[j]);
        if (same ? dot(u,v)>EPS : dot(v,sub(v,u))<=EPS) return 1;
    }
    return 0;
}
static int opposite(double x,double y) {
    return (x<=EPS && y>=-EPS) || (x>=-EPS && y<=EPS);
}
static int touches(V a,V b,V c,V d) {
    if (!near(box((Track){a,b}),box((Track){c,d}),EPS)) return 0;
    V u=sub(b,a), v=sub(d,c);
    return opposite(det(u,sub(c,a)),det(u,sub(d,a))) &&
           opposite(det(v,sub(a,c)),det(v,sub(b,c)));
}
static void shafts(Segment a,Segment b,int step,Totals *s) {
    if (!near(a.box,b.box,EPS)) return;
    Track x=a.origin,y=a.tip,z=b.origin,w=b.tip;
    int first=touches(x.a,y.a,z.a,w.a), last=touches(x.b,y.b,z.b,w.b);
    Track v=rel(y,x),u=rel(w,z);
    int hit=first||last||collinear(v,rel(z,x),0)||collinear(v,rel(w,x),0)
                       ||collinear(u,rel(x,z),0)||collinear(u,rel(y,z),0);
    record(s,CROSS,step,first,last,hit);
}
static void order(Track u,Track v,int step,Totals *s) {
    int a=fabs(det(u.a,v.a))<=EPS && dot(u.a,v.a)>EPS;
    int b=fabs(det(u.b,v.b))<=EPS && dot(u.b,v.b)>EPS;
    record(s,ORDER,step,a,b,a||b||collinear(u,v,1));
}
static double cubic(double a,Poly q,double t) {
    return ((a*t+q.a)*t+q.b)*t+q.c;
}
/* Minimize distance to a moving segment relative to a moving disk center.
   The endpoints move linearly. For projections inside the segment the squared
   line distance is C^2 / D with C=det(a,b), D=|b-a|^2. Interior stationary
   candidates satisfy C=0 or G=2 C' D - C D'=0. Include endpoint motion minima
   to cover projection changes, and evaluate the finite segment at candidates. */
static double swept(Track a,Track b,double best) {
    best=fmin(best,fmin(closest(a.a,a.b),closest(b.a,b.b)));
    Poly c=orient(a,b);
    Track v=rel(b,a);
    Poly d=product(v,v);
    double times[2];
    int n=roots(c,times);
    for (int j=0;j<n;j++) best=fmin(best,closest(at(a,times[j]),at(b,times[j])));
    double hi=2*c.a*d.a;
    Poly g={2*c.b*d.c-c.c*d.b,c.b*d.b+4*c.a*d.c-2*c.c*d.a,3*c.a*d.b};
    if (hi==0.) {
        n=roots(g,times);
        for (int j=0;j<n;j++) best=fmin(best,closest(at(a,times[j]),at(b,times[j])));
        return best;
    }
    /* Partition the cubic by its extrema and bisect each monotone piece. */
    double tt[4]={0.};
    n=roots((Poly){g.b,2*g.a,3*hi},tt+1);
    tt[n+1]=1.;
    for (int j=0;j<=n;j++) {
        double l=tt[j],r=tt[j+1],fl=cubic(hi,g,l),fr=cubic(hi,g,r);
        if (j>0) best=fmin(best,closest(at(a,l),at(b,l)));
        if ((fl<0.)==(fr<0.)) continue;
        for (int k=0;k<48;k++) {
            double m=.5*(l+r),fm=cubic(hi,g,m);
            if ((fl<0.)==(fm<0.)) l=m; else r=m;
        }
        best=fmin(best,closest(at(a,l),at(b,l)));
    }
    return best;
}
static void foreign(Segment arm,Track point,int step,Totals *s) {
    if (!near(arm.box,box(point),R)) return;
    Track a=rel(arm.origin,point),b=rel(arm.tip,point);
    double d0=closest(a.a,b.a),d1=closest(a.b,b.b);
    double ds=swept(a,b,fmin(d0,d1));
    double limit=(R-TOL)*(R-TOL);
    s->shaft_depth=fmax(s->shaft_depth,R-sqrt(ds));
    record(s,FOREIGN,step,d0<limit,d1<limit,ds<limit);
}
#ifdef _WIN32
__declspec(dllexport)
#endif
int check(int frames,int n,int m,const V *soma,const V *tips,Totals *s) {
    Segment *arms=malloc((size_t)n*m*sizeof(*arms));
    Box *cells=malloc((size_t)n*sizeof(*cells));
    if (!arms || !cells) { free(arms);free(cells);return 1; }
    s->shortest=DBL_MAX;
    double floor=(R-TOL)*(R-TOL),limit=(2*R-TOL)*(2*R-TOL);
    for (int f=0;f<frames-1;f++) {
        for (int i=0;i<n;i++) {
            Track origin={soma[i],soma[i+n]};
            cells[i]=box(origin);
            for (int j=0;j<m;j++) {
                int k=i*m+j;
                Track tip={tips[k],tips[k+n*m]},u=rel(tip,origin);
                arms[k]=(Segment){origin,tip,merge(box(origin),box(tip))};
                cells[i]=merge(cells[i],arms[k].box);
                double d=closest(u.a,u.b);
                s->shortest=fmin(s->shortest,sqrt(d));
                record(s,OWN,f,norm2(u.a)<floor,norm2(u.b)<floor,d<floor);
                for (int a=i*m;a<k;a++) order(u,rel(arms[a].tip,origin),f,s);
            }
        }
        for (int i=0;i<n;i++) for (int j=i+1;j<n;j++) {
            if (!near(cells[i],cells[j],2*R)) continue;
            Track a=arms[i*m].origin,b=arms[j*m].origin,u=rel(a,b);
            double d=closest(u.a,u.b);
            record(s,SOMA,f,norm2(u.a)<limit,norm2(u.b)<limit,d<limit);
            s->pair_depth=fmax(s->pair_depth,2*R-sqrt(d));
            for (int k=i*m;k<(i+1)*m;k++) foreign(arms[k],b,f,s);
            for (int k=j*m;k<(j+1)*m;k++) foreign(arms[k],a,f,s);
            if (!near(cells[i],cells[j],EPS)) continue;
            for (int k=i*m;k<(i+1)*m;k++) for (int l=j*m;l<(j+1)*m;l++)
                shafts(arms[k],arms[l],f,s);
        }
        soma+=n; tips+=n*m;
    }
    free(arms);free(cells);
    return 0;
}
"""


class Totals(ct.Structure):
    _fields_ = [("n", (ct.c_int64*4)*5), ("shortest", ct.c_double),
                ("pair_depth", ct.c_double), ("shaft_depth", ct.c_double)]


def _audit(check, soma, tips):
    tips = np.ascontiguousarray(tips, dtype=np.float64)
    soma = np.asarray(soma, dtype=np.float64)
    if tips.ndim != 4 or tips.shape[-1] != 2 or len(tips) < 2 or min(tips.shape) < 1:
        raise ValueError("Need at least two frames of XY tips, indexed by frame, cell, arm")
    frames, n, m, _ = tips.shape
    if soma.shape == (n, 2):
        soma = np.broadcast_to(soma, (frames, n, 2))
    if soma.shape != (frames, n, 2) or not np.isfinite(tips).all() or not np.isfinite(soma).all():
        raise ValueError("Invalid soma dimensions or nonfinite coordinates")
    out = Totals()
    if check(frames, n, m, np.ascontiguousarray(soma), tips, ct.byref(out)):
        raise MemoryError("Could not allocate audit workspace")
    counts = {f"{k}_{label}": out.n[i][j] for i, k in enumerate(KINDS)
              for j, label in enumerate(COUNTS)}
    return dict(frames=frames, cells=n, arms=m, shortest_um=out.shortest,
                soma_depth_um=out.pair_depth, foreign_depth_um=out.shaft_depth, **counts)


@contextmanager
def compiled():
    """Build and release the single-threaded library in a temporary directory."""
    local = Path(os.getenv("LOCALAPPDATA", "."))/"MicrogliaModels/validation-build"
    compiler = os.getenv("CC") or shutil.which("cc") or str(local/"ziglang/zig.exe")
    cmd = [compiler]
    env = os.environ.copy()
    if Path(compiler).stem == "zig":
        cmd.append("cc")
        env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(local/"cache"))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"audit.c"
        src.write_text(SOURCE, encoding="utf8")
        lib = src.with_suffix(".dll" if os.name == "nt" else ".so")
        subprocess.run(cmd+["-std=c99", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                            "-o", str(lib), src.name, "-lm"], cwd=tmp, env=env, check=True)
        dll = ct.CDLL(str(lib))
        check = dll.check
        matrix = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        check.argtypes = [ct.c_int]*3 + [matrix, matrix, ct.POINTER(Totals)]
        check.restype = ct.c_int
        def evaluate(soma, tips):
            if check is None:
                raise RuntimeError("The compiled audit has been released")
            return _audit(check, soma, tips)

        try:
            yield evaluate
        finally:
            check = None
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(dll._handle)
