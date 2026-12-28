#if defined(_WIN32)
#define CT_PUBLIC __declspec(dllexport)
#else
#define CT_PUBLIC __attribute__((visibility("default")))
#endif
// R51: optimize the integrated value of an interruptible presentation with a fixed final set.
#include <map>
#include <unordered_map>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <cstdio>
using namespace std;
using I=vector<int>;using V=vector<double>;
constexpr double SW=.70, CAP=60., EPS=1e-9, RISK=100., INF=1e30;
constexpr int Q=20; // conservative price discretization
struct Input{
    int n,m,ng; double d;
    const int *row,*col,*group,*slot;
    const double *mass,*L,*h,*b,*r,*xy,*fee,*tail; double reliable,scale,dispersion,credible;
};

using Mask=uint64_t;
inline void check(bool ok){if(!ok)throw logic_error("invalid schedule");}
struct Act {int p,k,slot; Mask bit;};
struct Model{
    const Input*x;I chosen;V rate;
    vector<pair<Mask,double>> weight;
    V cache;unordered_map<Mask,double> cold;
    Mask full=0;
    explicit Model(const Input*bank):x(bank){}
    void prepare(){
        const int m=int(chosen.size());check(m<62);
        if(!m)return;
        check(x->d>=1.);
        vector<Mask> seen(x->m);
        vector<char> taken(x->ng);double cap=0.;
        for(int j=0;j<m;j++){
            const int k=chosen[j];check(k>=0&&k<x->n);
            check(x->group[k]>=0&&x->group[k]<x->ng&&!taken[x->group[k]]);
            taken[x->group[k]]=1;cap+=x->r[k];check(cap<=RISK+1.e-7);
            Mask bit=Mask(1)<<j;full|=bit;
            double s=0.;
            for(int a=x->row[k];a<x->row[k+1];a++){
                const int q=x->col[a];check(q>=0&&q<x->m&&x->mass[q]>=0.);
                seen[q]|=bit;s+=x->mass[q];
            }
            check(x->L[k]>0.&&x->h[k]>=0.&&x->b[k]>=0.);
            rate.push_back(min(1.,x->h[k]/max(1.e-12,s)));
        }
        map<Mask,double> tmp;
        for(int q=0;q<x->m;q++)if(seen[q])tmp[seen[q]]+=x->mass[q];
        weight.assign(tmp.begin(),tmp.end());
        if(m<=15)cache.assign(size_t(1)<<m,-INF);
    }
    double calculate(Mask st)const{
        const double d=x->d;
        double l=0.,h=0.,g=0.,u=0.,b=0.;
        for(int j=0;j<int(chosen.size());j++)if(st&(Mask(1)<<j)){
            const int k=chosen[j];l+=x->L[k];h+=x->h[k];b+=x->b[k];
        }
        for(auto &w:weight){
            auto z=w.first&st;if(z==0)continue;
            double share=0.;
            for(int j=0;z&&share<1.;j++,z>>=1)if(z&1)share+=rate[j];
            g+=w.second;u+=min(1.,share)*w.second;
        }
        const double precision=min(1.,h/max(1.e-12,l)),recall=min(1.,g/d);
        return precision*recall/max(1.e-12,precision+recall)+min(d,u)/(d+l)-.106*b/d;
    }
    inline double value(Mask st){
        if(!st)return 0.;
        if(!cache.empty()){
            double &v=cache[size_t(st)];
            if(v==-INF)v=calculate(st);
            return v;
        }
        auto p=cold.find(st);
        if(p!=cold.end())return p->second;
        double v=calculate(st);cold[st]=v;return v;
    }
};
struct Work{
    int n,m;const Input*x;double cap,fixed,upper;
    vector<Act> a;vector<Model> y;
    V prices;
    double raw=0.,initial=0.,final0=0.;
    int tests=0,passes=0;
    Work(int n_,const Input*store,int count,const int*path,double top):n(n_),m(count),x(store),cap(top*n_),fixed(INF),upper(cap){
        check(n>0&&n<=96&&m>=0&&m<=50*n&&cap>0.);
        for(int p=0;p<n;p++)y.emplace_back(x+p);
        for(int i=0;i<m;i++){
            int p=path[i*2],k=path[i*2+1];check(p>=0&&p<n&&k>=0&&k<x[p].n);
            check(y[p].chosen.size()<61);
            a.push_back({p,k,x[p].slot[k],Mask(1)<<y[p].chosen.size()});
            y[p].chosen.push_back(k);
        }
        for(auto&q:y){q.prepare();final0+=q.value(q.full);}
        // prices[last+1, next]; special predecessor -1 is the free first opening.
        prices.resize((m+1)*m);
        for(int i=-1;i<m;i++)for(int j=0;j<m;j++){
            const Act &v=a[j];auto &b=x[v.p];
            double t=b.fee[v.k];
            if(i>=0){
                auto &h=a[i];
                if(h.p!=v.p||h.slot!=v.slot)t+=SW;
                else{
                    double dx=b.xy[v.k*2]-b.xy[2*h.k],dy=b.xy[v.k*2+1]-b.xy[2*h.k+1];
                    t+=.25*min(1.,hypot(dx,dy)/224.);
                }
            }
            prices[(i+1)*m+j]=t;
        }
    }
    inline bool same(int j,int k)const{return a[j].p==a[k].p&&a[j].slot==a[k].slot;}
    inline double test(const I&route,double &end){
        tests++;
        double fees[96]={},reward[96]={},elapsed=0.,area=0.;Mask state[96]={};int last=-1;
        for(int j:route){
            auto &v=a[j];double cost=prices[(last+1)*m+j];
            fees[v.p]+=cost;elapsed+=cost;
            if(fees[v.p]>60.+EPS||elapsed>upper+EPS)return -INF;
            auto &r=state[v.p];r|=v.bit;
            double z=y[v.p].value(r);
            area+=(z-reward[v.p])*(cap-elapsed);reward[v.p]=z;last=j;
        }
        end=elapsed;return area;
    }
    I greedy(const I&base){
        I r=base,tmp=r,best=r;
        Mask state[96]={};int last=-1;
        for(int j=0;j<m;j++){
            double bestscore=-INF,v0=0.;
            for(int i=j;i<m;i++){
                int k=i;while(k+1<m&&same(r[k],r[k+1]))k++;
                for(int z:{i,k}){
                    int pid=a[r[i]].p;auto &h=y[pid];Mask t=state[pid];double cost=0.;int prev=last;
                    for(int u=i;u<=z;u++){t|=a[r[u]].bit;cost+=prices[(prev+1)*m+r[u]];prev=r[u];}
                    double score=(h.value(t)-h.value(state[pid]))/cost;
                    if(score>bestscore+1.e-12){
                        tmp=r;rotate(tmp.begin()+j,tmp.begin()+i,tmp.begin()+z+1);
                        if(test(tmp,v0)>-INF){bestscore=score;best=tmp;}
                    }
                    if(i==k)break;
                }
            }
            check(bestscore>-INF);r=best;last=r[j];state[a[last].p]|=a[last].bit;
        }
        return r;
    }
    // Frozen-order acceleration. This cache is local to ONE scan, never shared between passes.
    struct Frame {
        V paid,area,incoming,delta;
        vector<Mask> mask;
        Frame(int m,int n):paid(m+1),area(m+1),incoming(m),delta(m),mask(size_t(m+1)*n,0){}
    };
    void record(Frame& f,const I& from){
        int prev=-1;
        double reward[96]={};
        for(int pos=0;pos<m;pos++){
            int j=from[pos];auto v=a[j];int p=v.p;
            const Mask* before=f.mask.data()+size_t(pos)*n;
            Mask* after=f.mask.data()+size_t(pos+1)*n;
            copy_n(before,n,after);
            after[p]|=v.bit;
            double z=y[p].value(after[p]);
            f.delta[j]=z-reward[p];reward[p]=z;
            f.incoming[pos]=prices[(prev+1)*m+j];
            f.paid[pos+1]=f.paid[pos]+f.incoming[pos];
            f.area[pos+1]=f.area[pos]+f.delta[j]*(cap-f.paid[pos+1]);prev=j;
        }
    }
    inline double localScore(const Frame& f,const I& plan,int lo,int hi,int p,int q){
        // Absolute costs and integration are accumulated in the identical sequential order.
        // Within [lo,hi] only the two moved images can change their intra-image order.
        double area=f.area[lo],paid=f.paid[lo];
        const Mask* masks=f.mask.data()+size_t(lo)*n;
        Mask x1=masks[p],x2=masks[q];
        double z1=y[p].value(x1),z2=y[q].value(x2);
        int prev=lo?plan[lo-1]:-1;
        for(int pos=lo;pos<=hi;pos++){
            int j=plan[pos];auto &v=a[j];
            paid+=prices[(prev+1)*m+j];prev=j;
            double gain=f.delta[j];
            if(v.p==p){
                x1|=v.bit;double val=y[p].value(x1);gain=val-z1;z1=val;
            }else if(v.p==q){
                x2|=v.bit;double val=y[q].value(x2);gain=val-z2;z2=val;
            }
            area+=gain*(cap-paid);
        }
        // Successor has a new incoming cost. Its state and all following gains are unchanged.
        if(hi+1<m){
            int j=plan[hi+1];
            paid+=prices[(prev+1)*m+j];
            area+=f.delta[j]*(cap-paid);
            for(int pos=hi+2;pos<m;pos++){
                paid+=f.incoming[pos];area+=f.delta[plan[pos]]*(cap-paid);
            }
        }
        return paid>upper+EPS?-INF:area;
    }
    I solve(double*info){
        I old(m);iota(old.begin(),old.end(),0);
        initial=test(old,raw);check(initial>-INF&&isfinite(initial));
        upper=min(cap,raw);
        double score=initial,end=raw;
        I cur=old;
        auto accept=[&](const I &r){
            double e=0.,v=test(r,e);
            if(v>score+1.e-9){cur=r;score=v;end=e;}
        };
        accept(greedy(old));
        I cand(m);Frame f(m,n);
        // Search all single displacements, consecutive viewport blocks and two-way exchanges.
        for(int step=0;step<min(24,m+1);step++){
            I from=cur;double before=score;
            record(f,from);
            auto screen=[&](int lo,int hi,int p,int q){
                double estimate=localScore(f,cand,lo,hi,p,q);
                if(estimate>score+1.e-9){
                    // All possible improvements still pass through the original fee and feasibility test.
                    double e=0.,v=test(cand,e);
                    if(v>-INF)check(estimate==v);
                    if(v>score+1.e-9){cur=cand;score=v;end=e;}
                }else tests++;
            };
            for(int i=0;i<m;i++){
                int hi=i;while(hi+1<m&&same(from[hi],from[hi+1]))hi++;
                for(int k=i;k<=hi;k++){
                    if(k>i+3&&k<hi)continue;
                    int len=k-i+1;
                    for(int j=0;j<=m-len;j++){
                        if(j==i&&len==1)continue;
                        cand=from;
                        if(j<i)rotate(cand.begin()+j,cand.begin()+i,cand.begin()+k+1);
                        else if(j>i)rotate(cand.begin()+i,cand.begin()+k+1,cand.begin()+j+len);
                        int lo=min(i,j),end0=max(k,j+len-1),pid=a[from[i]].p;
                        if(i!=j)screen(lo,end0,pid,pid);
                        if(len>1){
                            reverse(cand.begin()+j,cand.begin()+j+len);screen(lo,end0,pid,pid);
                        }
                    }
                }
                for(int j=i+2;j<m;j++){
                    cand=from;swap(cand[i],cand[j]);screen(i,j,a[from[i]].p,a[from[j]].p);
                }
            }
            if(score<=before+1.e-9)break;
            passes++;
        }
        auto checkids=cur;sort(checkids.begin(),checkids.end());check(checkids==old);
        check(abs(test(cur,end)-score)<1.e-8&&end<=raw+EPS&&score>=initial-EPS);
        info[0]=raw;info[1]=end;info[2]=initial/(cap*n);info[3]=score/(cap*n);
        info[4]=final0/n;info[5]=tests;info[6]=passes;
        return cur;
    }
};
extern "C" CT_PUBLIC int order51(int n,const Input*x,int m,const int*route,double top,int*out,double*info){
    try{
        Work a(n,x,m,route,top);
        I ids=a.solve(info);
        for(int j=0;j<m;j++)out[j]=ids[j];
        return m;
    }catch(...){return -1;}
}
