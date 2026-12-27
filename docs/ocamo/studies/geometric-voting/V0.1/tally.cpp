// Independent per-source response and exact one-to-one matching on sparse admissible edges.
// Matrices and vectors are row-major contiguous float64. No raw input or ground truth here.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
#include <map>
#include <utility>
#include <array>
#include <queue>
using namespace std;
constexpr double D=3.14159265358979323846/180., EP=.25*D, ET=12*D;
struct V {double x,y,z;};
inline V plusv(V a,V b,double u){return {a.x+b.x*u,a.y+b.y*u,a.z+b.z*u};}
inline V timesv(V a,double t){return {a.x*t,a.y*t,a.z*t};}
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V mv(const double* r,V a){
 return {dot({r[0],r[1],r[2]},a),dot({r[3],r[4],r[5]},a),dot({r[6],r[7],r[8]},a)};
}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline V dir(V a){return timesv(a,1./max(1e-24,sqrt(dot(a,a))));}
struct Edge{int i,j,mark;double l,r,p,t,o,c;};
struct Arc{int to,b,cap;double cost;};
static void linkg(vector<vector<Arc>>& G,int i,int j,double c){
 int a=G[i].size(),b=G[j].size();
 G[i].push_back({j,b,1,c});G[j].push_back({i,a,0,-c});
}
static void assign(vector<Edge>& E,const int *src,const int *dst){
 map<pair<int,int>,int> best;
 for(int i=0;i<int(E.size());i++)if(E[i].mark&1){
   pair<int,int> k={src[E[i].i],dst[E[i].j]};
   auto it=best.find(k);if(it==best.end()||E[it->second].c>E[i].c)best[k]=i;
 }
 if(best.empty())return;
 map<int,int> L,R;int n=2;
 for(auto &p:best){
    auto x=p.first;
    if(!L.count(x.first))L[x.first]=n++;
    if(!R.count(x.second))R[x.second]=n++;
 }
 vector<vector<Arc>> G(n);vector<array<int,3>> pos;
 for(auto x:L)linkg(G,0,x.second,0.);
 for(auto x:R)linkg(G,x.second,1,0.);
 for(auto &p:best){
    int i=L[p.first.first],j=R[p.first.second];
    pos.push_back({i,(int)G[i].size(),p.second});
    linkg(G,i,j,E[p.second].c);
 }
 // Shortest residual augmenting paths in stable ID order. No epsilon added to edge costs.
 for(;;){
    vector<double> d(n,1e90);d[0]=0.;
    vector<int> prev(n,-1),k(n);
    for(int pass=0;pass<n-1;pass++){
      bool changed=false;
      for(int a=0;a<n;a++)if(a!=1&&d[a]<1e80)
        for(int b=0;b<int(G[a].size());b++){
          auto &e=G[a][b];if(e.cap&&e.to!=0&&d[a]+e.cost<d[e.to]-1e-13){
            d[e.to]=d[a]+e.cost;prev[e.to]=a;k[e.to]=b;changed=true;
          }
        }
      if(!changed)break;
    }
    if(prev[1]<0)break;
    int limit=n;
    for(int cur=1;cur;){
      if(--limit<0)throw 1;
      int a=prev[cur];auto &e=G[a][k[cur]];e.cap=0;G[cur][e.b].cap=1;cur=a;
    }
 }
 for(auto q:pos)if(!G[q[0]][q[1]].cap)E[q[2]].mark|=4;
}
struct Segment {V a,b,j1,j2;double x,y,u,v,len;};
inline int prep(const double *K, V a,V b, Segment &z){
  V x=mv(K,a),y=mv(K,b);
  double lo=0.,hi=1.;
  const double u[]={x.z-1e-9,x.x,x.y,1599*x.z-x.x,899*x.z-x.y};
  const double v[]={y.z-1e-9,y.x,y.y,1599*y.z-y.x,899*y.z-y.y};
  for(int h=0;h<5;h++){
    if(u[h]<0&&v[h]<0)return -1;
    if(u[h]<0)lo=max(lo,u[h]/(u[h]-v[h]));
    if(v[h]<0)hi=min(hi,u[h]/(u[h]-v[h]));
  }
  if(lo>=hi)return -1;
  V delta=plusv(b,a,-1.);
  z.a=dir(plusv(a,delta,lo));z.b=dir(plusv(a,delta,hi));
  if(dot(z.a,z.b)>cos(D))return -2;
  z.j1=a;z.j2=b;x=mv(K,z.a);y=mv(K,z.b);
  z.x=x.x/x.z;z.y=x.y/x.z;z.u=y.x/y.z-z.x;z.v=y.y/y.z-z.y;
  z.len=sqrt(z.u*z.u+z.v*z.v);z.u/=z.len;z.v/=z.len;
  return 0;
}
inline void info(double *s,V j){
 s[2]+=.5*j.x*j.x;s[3]+=.5*j.x*j.y;s[4]+=.5*j.x*j.z;
 s[5]+=.5*j.y*j.y;s[6]+=.5*j.y*j.z;s[7]+=.5*j.z*j.z;
}
extern "C" long long tally(int n,int ns,int nt,int current,const double* K,const double* r,
 const V* a,const V* m,const double *tgt,const int*sg,const int*tg,const int* fixed,
 int* state,double *sums,double *edges,long long cap){
 long long num=0;
 try{
 vector<Segment> segment(ns);
 vector<Edge> E;
 for(int h=0;h<n;h++){
   E.clear();
   const double *U=r+9*h;
   for(int i=0;i<ns;i++){
    Segment& z=segment[i];int* rec=state+3*(h*ns+i);rec[0]=prep(K,mv(U,a[2*i]),mv(U,a[2*i+1]),z);rec[1]=rec[2]=-1;
    if(rec[0])continue;
    double best=1e100,exc=1e100;int winner=-1;Edge miss{};bool extra=false;
    for(int j=0;j<nt;j++){
        const double *q=tgt+5*j;
        double l=dot(z.a,m[j]),p=dot(z.b,m[j]),e=max(abs(l),abs(p));
        if(e>sin(2*EP)&&e>exc*EP)continue;
        double proj=clamp(z.u*q[2]+z.v*q[3],-1.,1.);
        double u=(z.x-q[0])*q[2]+(z.y-q[1])*q[3],v=u+proj*z.len;
        double ov=clamp((min(max(u,v),q[4])-max(min(u,v),0.))/max(1.e-10,min(abs(u-v),q[4])),0.,1.);
        double ep=asin(min(1.,e)),et=acos(abs(proj));
        double cost=ep/EP+et/ET+1.-ov;
        bool ok=ep<=EP&&et<=ET&&ov>=.25;
        bool near=ep<=2*EP&&et<=2*ET&&ov>=.125;
        if(!ok&&cost<exc){
            exc=cost;rec[2]=j;extra=!near;miss={i,j,0,l,p,ep,et,ov,cost};
        }
        if(!ok && !near)continue;
        if(ok){
          rec[0]++;
          if(cost<best){best=cost;winner=E.size();rec[1]=j;}
        }
        E.push_back({i,j,ok?(1+(fixed[i]==j?8:0)):0,l,p,ep,et,ov,cost});
    }
    if(winner>=0)E[winner].mark|=2;
    if(extra)E.push_back(miss);
   }
   assign(E,sg,tg);
   for(auto &e:E){
      auto &z=segment[e.i];
      for(int j=0;j<3;j++)if(e.mark&(2<<j)){
        double *s=sums+(h*3+j)*8;
        s[0]++;s[1]+=e.c;
        info(s,cross(z.j1,m[e.j]));info(s,cross(z.j2,m[e.j]));
      }
      if(num<cap){
        double *o=edges+num*10;
        o[0]=h;o[1]=e.i;o[2]=e.j;o[3]=e.mark;o[4]=e.l;o[5]=e.r;
        o[6]=e.p;o[7]=e.t;o[8]=e.o;o[9]=e.c;
      }
      num++;
   }
 }
 return num;
 }catch(...){return -1;}
}
