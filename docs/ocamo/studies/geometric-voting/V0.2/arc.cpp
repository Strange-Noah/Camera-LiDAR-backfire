// Unit-sphere segment queries. Tree boxes enclose arc midpoints. Expand the
// current angular bound by half the longest subarc in each subtree.
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <map>
#include <limits>
using namespace std;
using V=array<double,3>;
const double D=acos(-1.)/180.;
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
V add(V a,V b,double k=1.){for(int j=0;j<3;j++)a[j]+=k*b[j];return a;}
V scale(V a,double k){for(auto& x:a)x*=k;return a;}
V unit(V a){return scale(a,1./max(1.e-30,sqrt(dot(a,a))));}
V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
V rot(const V *U,V p){return {dot(U[0],p),dot(U[1],p),dot(U[2],p)};}
double sq(V a,V b){V v=add(a,b,-1.);return dot(v,v);}
struct S{
 V a,b,c,n,l,r,t;
 double radius;
 S(V a,V b,V t):a(a),b(b),t(t){
  c=unit(add(a,b));n=unit(cross(a,b));l=cross(n,a);r=cross(b,n);
  radius=max(sqrt(sq(c,a)),sqrt(sq(c,b)))+1e-13;
 }
 double dist2(V p)const{
   if(dot(p,l)<0.||dot(p,r)<0.)return min(sq(p,a),sq(p,b));
   double x=dot(n,p);return 2*x*x/(1.+sqrt(max(0.,1.-x*x)));
 }
};
struct Box{V lo,hi;double rad;int left,right,b,e;};
struct Index{
 vector<S> arcs;vector<int> order;vector<Box> tree;int root;
 Index(int n,const V* data){
  for(int j=0;j<n;j++){arcs.emplace_back(data[3*j],data[3*j+1],data[3*j+2]);order.push_back(j);}
  root=n?build(0,n):-1;
 }
 int build(int b,int e){
  Box q={{2,2,2},{-2,-2,-2},0.,-1,-1,b,e};
  for(int k=b;k<e;k++){
   auto& a=arcs[order[k]];q.rad=max(q.rad,a.radius);
   for(int t=0;t<3;t++){q.lo[t]=min(q.lo[t],a.c[t]);q.hi[t]=max(q.hi[t],a.c[t]);}
  }
  if(e-b>10){
   int m=(b+e)/2;V u=add(q.hi,q.lo,-1.);int t=max_element(u.begin(),u.end())-u.begin();
   nth_element(order.begin()+b,order.begin()+m,order.begin()+e,[&](int i,int j){
    return arcs[i].c[t]!=arcs[j].c[t]?arcs[i].c[t]<arcs[j].c[t]:i<j;});
   q.left=build(b,m);q.right=build(m,e);
  }
  tree.push_back(q);return int(tree.size())-1;
 }
 double bound(int id,V p)const{
  const auto& q=tree[id];double a=0;
  for(int t=0;t<3;t++){double y=max(0.,max(q.lo[t]-p[t],p[t]-q.hi[t]));a+=y*y;}
  return max(0.,sqrt(a)-q.rad);
 }
 template<class Fn> void walk(int id,V p,double &radius,Fn &f)const{
  auto& q=tree[id];
  if(q.left<0){
   for(int k=q.b;k<q.e;k++){
    int j=order[k];auto& a=arcs[j];double d=a.dist2(p);
    if(d<=radius*radius+1e-18)f(j,d);
   }
   return;
  }
  int i=q.left,j=q.right;double l=bound(i,p),r=bound(j,p);
  if(l>r){swap(i,j);swap(l,r);}
  if(l<=radius)walk(i,p,radius,f);
  if(r<=radius)walk(j,p,radius,f);
 }
};
extern "C" Index* create_index(int n,const V* a){return new Index(n,a);}
extern "C" void free_index(Index* t){delete t;}
extern "C" void nearest(Index* t,int n,const V* points,double limit,double* out){
 for(int i=0;i<n;i++){
  double r=2*sin(limit/2);bool any=false;
  auto f=[&](int j,double d){double x=sqrt(d);if(x<=r){r=x;any=true;}};
  if(t->root>=0)t->walk(t->root,points[i],r,f);
  out[i]=any?2.*asin(min(1.,r/2.)):INFINITY;
 }
}
// All admissible alternative edges, no top-k truncation. Status is a per-pose bitset.
extern "C" long long local_edges(Index* t,int n,int m,const V* rotations,const V* a,
 const V* tangent,const V* K,unsigned char* visible,double* out,long long capacity){
 long long count=0;
 for(int h=0;h<n;h++)for(int i=0;i<m;i++){
  auto U=rotations+3*h;V p=rot(U,a[i]),z=rot(K,p);
  if(z[2]<=1e-9 || z[0]<0 || z[1]<0 || z[0]>1599*z[2] || z[1]>899*z[2])continue;
  V v=rot(K,rot(U,tangent[i]));
  V u={z[2]*v[0]-v[2]*z[0],z[2]*v[1]-v[2]*z[1],0};
  bool dir=dot(u,u)>1e-22;visible[h*m+i]=1+int(dir);if(dir)u=unit(u);
  double radius=2*sin(.125*D);
  auto f=[&](int j,double d){
    double c=dir?min(1.,abs(dot(u,t->arcs[j].t))):1.;
    if(c<cos(15*D))return;
    double theta=acos(c),dist=2*asin(sqrt(d)*.5);
    if(dist>.25*D)return;
    if(count<capacity){
     double* v=out+5*count;
     v[0]=h;v[1]=i;v[2]=j;v[3]=dist;v[4]=theta;
    }
    count++;
  };
  if(t->root>=0)t->walk(t->root,p,radius,f);
 }
 return count;
}

// Collapse parallel edges in the supplied precedence order. Optimal matching
// decomposes into connected components. Include zero-gain augmentations.
extern "C" int assign_edges(int n,const int* pairs,const double* quality,unsigned char* taken){
 map<pair<int,int>,int> best;
 for(int i=0;i<n;i++){
  pair<int,int> k={pairs[2*i],pairs[2*i+1]};
  auto it=best.find(k);if(it==best.end()||quality[i]>quality[it->second])best[k]=i;
 }
 map<int,int> L,R;int size=0;
 for(auto& p:best){
  auto [a,b]=p.first;
  if(!L.count(a))L[a]=size++;
  if(!R.count(b))R[b]=size++;
 }
 vector<int> parent(size);iota(parent.begin(),parent.end(),0);
 auto findroot=[&](int i){while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}return i;};
 for(auto &p:best){
  auto [a,b]=p.first;parent[findroot(L[a])]=findroot(R[b]);
 }
 map<int,vector<int>> components;
 for(auto &p:best)components[findroot(L[p.first.first])].push_back(p.second);
 for(auto& g:components){
  auto& ids=g.second;
  if(ids.size()==1){taken[ids[0]]=1;continue;}
  map<int,int> x,y;int z=2;
  for(int i:ids){
   int a=pairs[2*i],b=pairs[2*i+1];
   if(!x.count(a))x[a]=z++;
   if(!y.count(b))y[b]=z++;
  }
  struct Edge{int u,v,index;long double cost;};
  vector<Edge> arcs;
  for(auto p:x)arcs.push_back({0,p.second,-1,0});
  for(int i:ids)arcs.push_back({x[pairs[2*i]],y[pairs[2*i+1]],i,-quality[i]});
  for(auto p:y)arcs.push_back({p.second,1,-1,0});
  for(;;){
   vector<long double>d(z,INFINITY);d[0]=0;
   vector<int> back(z,-1);
   for(int k=0;k<z-1;k++){
    bool changed=false;
    for(int j=0;j<int(arcs.size());j++){
     auto &e=arcs[j];
     if(e.u!=1&&e.v!=0&&d[e.u]+e.cost<d[e.v]){
      d[e.v]=d[e.u]+e.cost;back[e.v]=j;changed=true;
     }
    }
    if(!changed)break;
   }
   if(back[1]<0||d[1]>0)break;
   int cnt=z;
   for(int j=1;j;){
    if(--cnt<0||back[j]<0)return -1;
    auto& e=arcs[back[j]];if(e.index>=0)taken[e.index]^=1;
    j=e.u;swap(e.u,e.v);e.cost=-e.cost;
   }
  }
 }
 return 0;
}

// Greedy complete linkage in canonical order. A cluster has at most five members.
extern "C" int cluster(int n,const int* frame,const V* ray,const V* m,const double* range,int* label){
 vector<array<int,5>> groups;vector<int> len;
 for(int i=0;i<n;i++){
  int g=0;
  for(;g<int(groups.size());g++){
   if(frame[groups[g][len[g]-1]]==frame[i])continue;
   bool ok=true;
   for(int k=0;k<len[g];k++){
    int j=groups[g][k];
    if(dot(ray[i],ray[j])<cos(D)||abs(dot(m[i],m[j]))<cos(5*D)||
       abs(range[i]-range[j])>.1*min(range[i],range[j])){ok=false;break;}
   }
   if(ok)break;
  }
  if(g==int(groups.size())){groups.push_back({});len.push_back(0);}
  if(len[g]>=5)return -1;
  groups[g][len[g]++]=i;label[i]=g;
 }
 return int(groups.size());
}
