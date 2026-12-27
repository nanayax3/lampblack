/* sculpt.c - a small sphere tracer for modelling a lay figure before painting it.
   Built by sculpt.py. Primitives are round cones and rotated ellipsoids, blended inside a group. */
#include <math.h>
#include <stdlib.h>
typedef struct {float x,y,z;} V;
static V v(float x,float y,float z){V r={x,y,z};return r;}
static V sub(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
static V add(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
static V mul(V a,float s){return v(a.x*s,a.y*s,a.z*s);}
static float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static float len(V a){return sqrtf(dot(a,a));}
static V nrm(V a){return mul(a,1.f/(len(a)+1e-9f));}
/* prim: 0 type, 1 group, 2-4 a, 5-7 b|radii, 8 ra, 9 rb, 10-18 rot rows */
#define PS 19
/* group: 0 start, 1 count, 2 k, 3-5 centre, 6 radius, 7 fold amplitude, 8 fold scale */
#define GS 9
static const float *P,*G; static int NG;
static float prim(const float*q,V p){
  V a=v(q[2],q[3],q[4]);
  if(q[0]<.5f){ V b=v(q[5],q[6],q[7]),pa=sub(p,a),ba=sub(b,a);
    float h=dot(pa,ba)/(dot(ba,ba)+1e-9f); h=h<0?0:h>1?1:h;
    return len(sub(pa,mul(ba,h)))-(q[8]+(q[9]-q[8])*h);}
  V d=sub(p,a),l=v(dot(d,v(q[10],q[11],q[12])),dot(d,v(q[13],q[14],q[15])),dot(d,v(q[16],q[17],q[18])));
  V s=v(l.x/q[5],l.y/q[6],l.z/q[7]),t=v(s.x/q[5],s.y/q[6],s.z/q[7]);
  float k0=len(s),k1=len(t); if(k1<1e-6f)return -fminf(q[5],fminf(q[6],q[7]));
  return k0*(k0-1.f)/k1;}
static float map(V p,int*id){
  float best=1e9f;int bi=-1;
  for(int g=0;g<NG;g++){const float*q=G+g*GS;
    float bd=len(sub(p,v(q[3],q[4],q[5])))-q[6];
    if(bd>best)continue;
    if(bd>.06f){ if(bd<best){best=bd;bi=g;} continue;}
    float k=q[2],d=1e9f;int s=(int)q[0],n=(int)q[1];
    for(int i=0;i<n;i++){float e=prim(P+(s+i)*PS,p);
      if(k<1e-5f){if(e<d)d=e;}
      else{float h=k-fabsf(d-e);h=h>0?h/k:0;d=fminf(d,e)-h*h*k*.25f;}}
    if(q[7]>0&&d<.05f){float f=q[8];
      d+=q[7]*(sinf(p.x*f+2.3f*sinf(p.y*f*.45f+p.z*3.f))*sinf(p.y*f*.55f+p.z*f*.6f+1.7f*sinf(p.x*f*.3f)));}
    if(d<best){best=d;bi=g;}}
  if(id)*id=bi; return best;}
static V normal(V p){float e=.0012f;
  return nrm(v(map(v(p.x+e,p.y,p.z),0)-map(v(p.x-e,p.y,p.z),0),
    map(v(p.x,p.y+e,p.z),0)-map(v(p.x,p.y-e,p.z),0),map(v(p.x,p.y,p.z+e),0)-map(v(p.x,p.y,p.z-e),0)));}
static float shade(V o,V d,float far,float k){float t=.012f,r=1;
  for(int i=0;i<48&&t<far;i++){float h=map(add(o,mul(d,t)),0);if(h<.0004f)return 0;
    float q=k*h/t;if(q<r)r=q;t+=h<.006f?.006f:h>.15f?.15f:h*.85f;}return r;}
/* out per pixel: id, x,y,z, nx,ny,nz, ao, light0, light1 */
void render(const float*prims,const float*groups,int ng,int W,int H,const float*cam,const float*lights,int nl,float*out){
  P=prims;G=groups;NG=ng;
  V o=v(cam[0],cam[1],cam[2]),f=nrm(sub(v(cam[3],cam[4],cam[5]),o));float foc=cam[6];
  V r=nrm(v(-f.z,0,f.x)),u=v(r.y*f.z-r.z*f.y,r.z*f.x-r.x*f.z,r.x*f.y-r.y*f.x);
#pragma omp parallel for schedule(dynamic,4)
  for(int j=0;j<H;j++)for(int i=0;i<W;i++){
    float*q=out+(j*W+i)*10;float x=(i+.5f-W*.5f)/(W*.5f)*foc,y=(H*.5f-j-.5f)/(W*.5f)*foc;
    V d=nrm(add(f,add(mul(r,x),mul(u,y))));float t=1.2f;int id=-1;
    float tg=d.y<-1e-4f?-o.y/d.y:1e9f;int hit=0;
    for(int s=0;s<160&&t<14;s++){float h=map(add(o,mul(d,t)),&id);if(h<.0006f){hit=1;break;}t+=h*.85f;if(t>tg)break;}
    V p,n;
    if(hit&&t<=tg){p=add(o,mul(d,t));n=normal(p);}
    else if(tg<14){id=-2;p=add(o,mul(d,tg));n=v(0,1,0);}
    else{q[0]=-1;continue;}
    q[0]=id;q[1]=p.x;q[2]=p.y;q[3]=p.z;q[4]=n.x;q[5]=n.y;q[6]=n.z;
    float ao=0,w=1;for(int k=1;k<=6;k++){float h=.018f*k*k*.6f+.008f;V a=add(p,mul(n,h));float m=map(a,0);if(id!=-2&&a.y<m)m=a.y;ao+=w*fmaxf(0,h-fmaxf(0,m));w*=.72f;}
    q[7]=expf(-ao*6.f);V o2=add(p,mul(n,.004f));
    for(int k=0;k<nl&&k<2;k++){const float*L=lights+k*5;V l;float far;
      if(L[3]>.5f){V e=sub(v(L[0],L[1],L[2]),p);far=len(e);l=mul(e,1/far);}else{l=nrm(v(L[0],L[1],L[2]));far=3;}
      q[8+k]=dot(n,l)>-.2f?shade(o2,l,far,L[4]):0;}
  }}
