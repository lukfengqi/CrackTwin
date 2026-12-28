// Dinic blocking flows with a final minimum-cut check for the point-to-point audit.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
using std::vector;
constexpr double eps=1.e-12;
static void ok(bool x){if(!x)throw std::runtime_error("graph validation failed");}
struct Flow {
    struct E {int v,next;double x;};
    vector<E> g;
    vector<int> head,level,ptr,que;
    int n,t;
    Flow(int N):head(N,-1),level(N),ptr(N),que(N),n(N),t(N-1){}
    void edge(int a,int b,double c){
        g.push_back({b,head[a],c});head[a]=(int)g.size()-1;
        g.push_back({a,head[b],0.});head[b]=(int)g.size()-1;
    }
    bool bfs(){
        std::fill(level.begin(),level.end(),-1);
        int nr=0;que[nr++]=0;level[0]=0;
        for(int k=0;k<nr;k++){
            int v=que[k];
            if(level[t]>=0 && level[v]>=level[t])break;
            for(int j=head[v];j!=-1;j=g[j].next){
                auto e=g[j];
                if(e.x>eps && level[e.v]<0){que[nr++]=e.v;level[e.v]=level[v]+1;}
            }
        }
        return level[t]>=0;
    }
    double dfs(int v,double cap){
        if(v==t)return cap;
        for(int &id=ptr[v];id!=-1;id=g[id].next){
            E& e=g[id];
            if(e.x>eps&&level[e.v]==level[v]+1){
                double z=dfs(e.v,std::min(cap,e.x));
                if(z>eps){e.x-=z;g[id^1].x+=z;return z;}
            }
        }
        level[v]=-1;
        return 0.;
    }
    double solve(){
        double r=0.;
        while(bfs()){
            ptr=head;
            for(;;){
                double y=dfs(0,1.e15);
                if(y<=eps)break;
                r+=y;
            }
        }
        return r;
    }
};
// Each candidate row is a length-weighted sample. Bidirectional proximity is
// measured on the same graph. The level of an edge is the first admitting radius.
EXPORT int allocate_points(int n,int m,int a,int b,const double* h,const double* w,
                      const int32_t* p,const int32_t* j,const uint8_t* threshold,
                      const int32_t* selected,int radius,double *out){
    try{
        ok(n>=0&&m>=0&&a>=0&&b>=0&&b<=n&&p[0]==0&&p[n]==a&&radius>=1&&radius<=3);
        Flow f(b+m+2);
        long double L=0.,H=0.,G=0.,D=0.,cut=0.;
        vector<int> active(m,0),used(n,0);
        int sz=0;
        for(int r=0;r<b;r++){
            int q=selected[r];
            ok(0<=q&&q<n&&!used[q]&&p[q]>=0&&p[q]<=p[q+1]&&p[q+1]<=a&&h[q]>0&&std::isfinite(h[q]));
            used[q]=1;sz+=p[q+1]-p[q];L+=h[q];
        }
        ok(L<1.e10);
        f.g.reserve(2*(m+b+sz));
        for(int r=0;r<b;r++){
            int q=selected[r];bool hit=false;
            for(int k=p[q];k<p[q+1];k++){
                ok(j[k]>=0&&j[k]<m&&threshold[k]>=1&&threshold[k]<=3);
                if(threshold[k]<=radius){
                    f.edge(1+r,b+1+j[k],double(L)+1.);
                    hit=true;active[j[k]]=1;
                }
            }
            if(hit)H+=h[q];
            f.edge(0,1+r,h[q]);
        }
        for(int k=0;k<m;k++){
            ok(w[k]>0&&std::isfinite(w[k]));
            D+=w[k];if(active[k])G+=w[k];
            if(active[k])f.edge(b+1+k,f.t,w[k]);
        }
        double flow=f.solve();
        // Recover the cut directly from original capacities and the reachable side.
        for(int r=0;r<b;r++){
            int q=selected[r];
            if(f.level[1+r]<0)cut+=h[q];
            else for(int k=p[q];k<p[q+1];k++)if(threshold[k]<=radius)ok(f.level[1+b+j[k]]>=0);
        }
        for(int k=0;k<m;k++)if(f.level[1+b+k]>=0)cut+=w[k];
        ok(flow<=H+1.e-7 && flow<=G+1.e-7 && std::abs(cut-flow)<1.e-7);
        out[0]=double(L);out[1]=double(H);out[2]=double(G);out[3]=flow;out[4]=double(D);out[5]=double(cut);
        return 0;
    }catch(...){return 1;}
}
