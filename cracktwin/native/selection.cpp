#if defined(_WIN32)
#define CT_PUBLIC __declspec(dllexport)
#else
#define CT_PUBLIC __attribute__((visibility("default")))
#endif
// R51 conditional residual valuation. Common pricing, support, solver and strict ceilings inherited from R48.3.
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
struct Shape{
    int mode,greedy,order,search;
    double charge,tau,conf;
};
void ensure(bool b){if(!b)throw logic_error("invalid");}
inline double sq(double x){return x*x;}
inline double pos(double x){return max(0.,x);}
inline double f(double h,double l,double g,double d){return 2.*h*g/max(1.e-10,d*h+l*g);}
struct Sum{
    double h=0,l=0,g=0,b=0,r=0,total=0,danger=0;
};
struct Photo{
    Input x;Shape mode;double d,s,conflict=0.,edge=0.;V orig,rate,danger;I ptr,occ;
    inline double move(int a,int b)const{
        if(a<0||b<0||x.slot[a]!=x.slot[b])return SW;
        return .25*min(1.,sqrt(sq(x.xy[a*2]-x.xy[b*2])+sq(x.xy[a*2+1]-x.xy[b*2+1]))/224.);
    }
    Photo(const Input&src,Shape opt):x(src),mode(opt),d(x.d),s(0.),orig(x.n),rate(x.n),danger(x.n),ptr(x.m+1,0){
        if(!x.n){d=1.;return;}
        ensure(x.m>0&&x.ng>0&&x.d>0.&&x.row[0]==0);
        occ.resize(x.row[x.n]);
        for(int k=0;k<x.m;k++){ensure(isfinite(x.mass[k])&&x.mass[k]>=0.);s+=x.mass[k];}
        for(int i=0;i<x.n;i++){
            ensure(x.group[i]>=0&&x.group[i]<x.ng&&x.slot[i]>=0&&x.slot[i]<4&&x.row[i+1]>=x.row[i]);
            for(int k=x.row[i];k<x.row[i+1];k++){
                int a=x.col[k];ensure(a>=0&&a<x.m);
                ptr[a+1]++;orig[i]+=x.mass[a];
            }
        }
        for(int i=0;i<x.n;i++)
            rate[i]=min(1.,x.h[i]/max(1.e-10,orig[i]));
        // Available cue: strongest length-regularized predicted foreground fraction.
        double pstar=0.;
        for(int i=0;i<x.n;i++)pstar=max(pstar,x.h[i]/(8.+x.L[i]));
        const double ambient=min(1.,.25+3.75*pos(x.dispersion-.045));
        const double lambda=(mode.mode==6)?0.:ambient*sq(pstar);
        for(int i=0;i<x.n;i++){
            const double margin=pos(pstar-x.h[i]/x.L[i]-.08);
            danger[i]=x.L[i]*sq(margin)*lambda;
        }
        partial_sum(ptr.begin(),ptr.end(),ptr.begin());
        I w=ptr;
        for(int i=0;i<x.n;i++)for(int k=x.row[i];k<x.row[i+1];k++)occ[w[x.col[k]]++]=i;
    }
    inline Sum added(const Sum&a,int i,double g,double credit)const{
        return Sum{a.h+credit,a.l+x.L[i],a.g+g,a.b+x.b[i],a.r+x.r[i],a.total+x.h[i],a.danger+danger[i]};
    }
    inline double utility(const Sum&a)const;
};
struct State{
    const Photo *p;
    Sum a;I taken; vector<unsigned char> seen; V left,extra,best;
    explicit State(const Photo &P):p(&P),taken(P.x.ng),seen(P.x.m),left(P.orig),extra(P.x.n),best(P.x.m,0.){
        for(int i=0;i<P.x.n;i++)extra[i]=P.orig[i]*P.rate[i];
    }
    inline Sum add(int i)const{
        return p->added(a,i,max(0.,left[i]),max(0.,extra[i]));
    }
    inline bool available(int i)const{
        const Input&x=p->x;
        const double rem=p->mode.mode==7?left[i]:extra[i];
        return !taken[x.group[i]]&&a.r+x.r[i]<=RISK+EPS&&rem>1.e-7&&rem>1.e-6*p->orig[i];
    }
    void take(int i){
        const Input&x=p->x;
        ensure(!taken[x.group[i]]&&a.r+x.r[i]<=RISK+EPS);
        taken[x.group[i]]=1;
        a=add(i);
        for(int k=x.row[i];k<x.row[i+1];k++){
            int j=x.col[k];
            double u=best[j],v=min(1.,u+p->rate[i]),m=x.mass[j];
            const bool fresh=seen[j]==0;
            if(v<=u&&!fresh)continue;
            seen[j]=1;
            best[j]=v;
            for(int r=p->ptr[j];r<p->ptr[j+1];r++){
                int w=p->occ[r];
                if(fresh)left[w]-=m;
                extra[w]-=m*max(0.,min(p->rate[w],1.-u)-min(p->rate[w],1.-v));
            }
        }
    }
};
struct Plan{double u=-INF,c=0.;I list;};
struct Line{int first=-1,last=-1;};
struct Bill{
    Line slots[4];double c=0.;
    inline double increment(const Photo&p,int i)const{
        const Line&a=slots[p.x.slot[i]];
        return p.x.fee[i]+min(p.move(a.last,i),p.move(a.first,i));
    }
    void add(const Photo&p,int i,I&ids){
        Line&a=slots[p.x.slot[i]];
        c+=increment(p,i);
        if(a.first<0){a.first=a.last=i;ids.push_back(i);}
        else if(p.move(a.last,i)<=p.move(a.first,i)){
            auto it=find(ids.begin(),ids.end(),a.last);
            ensure(it!=ids.end());ids.insert(it+1,i);a.last=i;
        }else{
            auto it=find(ids.begin(),ids.end(),a.first);
            ensure(it!=ids.end());ids.insert(it,i);a.first=i;
        }
    }
};

inline double Photo::utility(const Sum&a)const{
    if(a.l<=0.)return 0.;
    // Sum incidence flows, clipped once at each column. Each row stays below its h_i.
    // T is feasible even when several weak partial responses share a position.
    double miss=min(1.,max(0.,mode.conf*x.reliable)),w=x.dispersion;
    // Two bounded public measurements, computed once before considering counterfactual sets.
    const double alpha=.5+.335*conflict+.235*edge;
    const double creditLimit=1.30+.14*conflict+.12*edge;
    auto score=[&](double D){
        double unique=2.*a.h/(a.l+D);
        double reverse=f(min(a.total,creditLimit*a.h),a.l,min(a.g,D),D);
        if(mode.mode==7)return f(a.total,a.l,min(a.g,D),D);
        return mode.mode==5?unique:((1.-alpha)*unique+alpha*reverse);
    };
    const double base=score(d);
    const double robust=base+w*(score(.80*d)+score(1.25*d)-2.*base);
    const double fee=(1.-.41*conflict)*mode.charge*(1.+w*(1.+min(1.,a.g/d)))*a.b+(1.5-.60*conflict)*a.danger;
    const double trust=x.credible;
    const double reward=(1.-miss)*robust+miss*(.30*score(1.5*d)+.70*x.scale*a.g/d);
    const double penalty=(1.-miss)*fee+miss*x.scale*.80*mode.charge*a.r;
    return trust*reward-(trust*penalty+(1.-trust)*mode.charge*a.l)/d;
}

struct Frontier{
    const Photo&p;vector<Plan> grid;
    explicit Frontier(const Photo&q):p(q),grid(int(CAP*Q)+1){
        grid[0].u=0;
    }
    void branch(int style){
        State s(p);I ids;
        Bill bill;
        for(;;){
            double value=p.utility(s.a),best=0.;
            int pick=-1;
            for(int i=0;i<p.x.n;i++)if(s.available(i)){
                double price=bill.increment(p,i),total=bill.c+price;
                if(total>CAP+EPS)continue;
                double g=s.left[i];
                const Sum a=s.add(i);
                const double u=p.utility(a);
                int j=int(ceil(total*Q-1.e-10));
                if(u>value+1.e-10&&j>0&&j<=int(CAP*Q)&&u>grid[j].u+1.e-12){
                    Plan&r=grid[j];r.u=u;r.c=total;r.list=ids;
                    Bill test=bill;test.add(p,i,r.list);
                }
                double rank=(u-value)/price;
                if(style==6)rank=(u-value)/(price+.23*(p.x.L[i]-p.x.h[i])+1.);
                if(style==7)rank=(p.x.h[i]*p.x.h[i]/p.x.L[i])*(g/max(1.e-8,p.orig[i]))/(price*p.d);
                if(style==1)rank=(u-value)/(price+3.);
                if(style==2)rank=(u-value)/(price+.35*p.x.b[i]);
                if(style==4)rank=g/(price+.05*p.x.b[i]+.06*p.x.r[i])/(p.d+.001);
                if(style==5)rank=(u-value)/(price+.16*p.x.tail[i]);
                if(style==3)rank=(g/(1.+p.x.b[i]/p.x.L[i])+p.x.h[i]*(g/p.orig[i]))/(price*p.d);
                if(rank>best+1.e-12){best=rank;pick=i;}
            }
            if(pick<0)break;
            s.take(pick);bill.add(p,pick,ids);
        }
    }
    void polish(){
        // Reconstruct expensive and short solutions with one deletion. The free
        // interval can be reassigned to a different window or alternative group.
        vector<I> roots;
        double record=0.;int start=0;
        for(int j=1;j<int(grid.size());j++)if(grid[j].u>record+1.e-9){
            record=grid[j].u;
            if(j>=start+70){roots.push_back(grid[j].list);start=j;}
        }
        for(auto&ids:roots){
            if(ids.size()<2)continue;
            const int count=int(ids.size());
            for(int h=0;h<min(count,3);h++){
                State s(p);Bill bill;I path;
                const int skip=h*(count-1)/min(count-1,2);
                for(int k=0;k<count;k++)if(k!=skip){
                    int j=ids[k];if(s.available(j)){bill.add(p,j,path);s.take(j);}
                }
                double val=p.utility(s.a);
                for(int i=0;i<p.x.n;i++)if(s.available(i)){
                    double total=bill.c+bill.increment(p,i);
                    if(total>CAP+EPS)continue;
                    int j=int(ceil(total*Q-1.e-10));
                    if(j<=0||j>int(CAP*Q))continue;
                    double u=p.utility(s.add(i));
                    if(u>val+1.e-10&&u>grid[j].u+1.e-12){
                        Plan&r=grid[j];r.u=u;r.c=total;r.list=path;
                        Bill test=bill;test.add(p,i,r.list);
                    }
                }
            }
        }
    }
    I keys(){
        branch(0);
        if(p.mode.search>0){branch(1);branch(2);branch(3);}
        if(p.mode.search>=2){branch(4);branch(5);if(p.mode.search>=3){branch(6);branch(7);}polish();}
        return frontierKeys();
    }
    void expand(const I&chosen){
        // Supply the next DP pass with all one-for-one exchanges and insertions
        // around the previous exact billing solution. No target or photo ID.
        for(int omit=-1;omit<int(chosen.size());omit++){
            State state(p);I ids;Bill bill;
            for(int i=0;i<int(chosen.size());i++)if(i!=omit){
                int a=chosen[i];if(!state.available(a))continue;
                state.take(a);bill.add(p,a,ids);
            }
            int j=int(ceil(bill.c*Q-1.e-10));
            double v=p.utility(state.a);
            if(j>0&&j<grid.size()&&v>grid[j].u+1.e-12)grid[j]=Plan{v,bill.c,ids};
            for(int i=0;i<p.x.n;i++)if(state.available(i)){
                double total=bill.c+bill.increment(p,i);
                if(total>CAP+EPS)continue;
                j=int(ceil(total*Q-1.e-10));if(j<=0||j>=grid.size())continue;
                double u=p.utility(state.add(i));
                if(u>grid[j].u+1.e-12&&u>v+1.e-12){
                    Plan&r=grid[j];r.u=u;r.c=total;r.list=ids;
                    Bill tmp=bill;tmp.add(p,i,r.list);
                }
            }
        }
    }
    I frontierKeys()const{
        double top=0.;I use{0};
        for(int j=1;j<int(grid.size());j++)if(grid[j].u>top+1.e-12){
            use.push_back(j);top=grid[j].u;
        }
        return use;
    }
};
struct Block{
    int photo;I ids;double value=0.,cost=0.,bad=0.;
};
using Pair=pair<int,int>;
struct Solver{
    vector<Photo> photos;
    vector<State> states;
    int n;
    Shape shape;
    vector<Pair> route;
    V spent;
    double clock=0.;
    int last=-1,where=-1;
    double B;
    Solver(const Input*v,int n_,const Shape&opt,double cap47):n(n_),shape(opt),spent(n_,0.),B(cap47*n_){
        photos.reserve(n);states.reserve(n);
        for(int i=0;i<n;i++)photos.emplace_back(v[i],opt);
        for(int i=0;i<n;i++)states.emplace_back(photos[i]);
    }
    inline double dt(int p,int i)const{
        return photos[p].x.fee[i]+(last<0?0.:(p==last?photos[p].move(where,i):SW));
    }
    void add(int p,int i){
        double c=dt(p,i);
        spent[p]+=c;clock+=c;
        ensure(clock>B+1.e-8||spent[p]<=CAP+1.e-7);
        states[p].take(i);route.emplace_back(p,i);
        last=p;where=i;
    }
    // The optional splits below never exceed the true available budget.
    // Credit mass shared across all selected proposals exactly once.
    void reorder(vector<Block>&pending, double reserve){
        if(shape.order<2)return;
        ensure(shape.tau>0.);
        V booked(n,0.);
        for(auto&b:pending){booked[b.photo]+=b.cost;reserve-=b.cost;}
        ensure(reserve>=-1.e-7);
        // Split one of the still combined viewports if this reduces the largest
        // inversion between marginal recall and likely background burden.
        while(true){
            int winner=-1;double best=0.,picked=0.;
            Block head{},tail{};
            for(int j=0;j<(int)pending.size();j++){
                auto &b=pending[j];if(b.ids.size()<2)continue;
                auto &q=photos[b.photo];auto &x=q.x;
                I ids=b.ids;
                auto rate=[&](int a){return q.orig[a]/(.5+x.fee[a]+shape.tau*(x.tail[a]+q.danger[a]));};
                stable_sort(ids.begin(),ids.end(),[&](int a,int e){return rate(a)>rate(e);});
                V rel(ids.size());double all=0.;
                for(int k=0;k<(int)ids.size();k++){
                    rel[k]=q.orig[ids[k]];all+=rel[k];
                }
                if(all<=1.e-10)continue;
                for(int s=1;s<(int)ids.size();s++){
                    Block a{b.photo},z{b.photo};
                    Bill t1,t2;
                    for(int k=0;k<(int)ids.size();k++){
                        auto &m=k<s?a:z;auto &bill=k<s?t1:t2;
                        int id=ids[k];
                        m.bad+=x.tail[id]+q.danger[id];m.value+=b.value*rel[k]/all;
                        bill.add(q,id,m.ids);
                        m.cost=bill.c;
                    }
                    double extra=a.cost+z.cost-b.cost;
                    if(extra>reserve+EPS||booked[b.photo]+extra>CAP+EPS)continue;
                    double improve=(a.value*(z.bad+z.cost/shape.tau)-z.value*(a.bad+a.cost/shape.tau))/(1.+extra);
                    if(improve>best+1.e-8){
                        winner=j;head=a;tail=z;best=improve;picked=extra;
                    }
                }
            }
            if(winner<0)break;
            reserve-=picked;booked[head.photo]+=picked;
            pending[winner]=head;pending.push_back(tail);
        }
    }
    void form(){
        double extra=0.;
        if(shape.order>=2)for(auto &q:photos)if(q.x.n){
            // A surplus of local support over the global estimate points to a greater
            // need to separate questionable and strong proposals.
            double excess=pos(q.s/q.d-1.);
            extra+=.015+.31*excess/(.45+excess);
        }
        int cap=int(floor(Q*(B+SW-extra)+1.e-8));
        vector<Frontier> fs;fs.reserve(n);
        for(auto&photo:photos)fs.emplace_back(photo);
        vector<I> best(n);
        double known=0.;
        int rounds=(shape.search>=4?3:1);
        for(int pass=0;pass<rounds;pass++){
            V cur(cap+1,-INF),next(cap+1);cur[0]=0.;
            vector<I> take(n,I(cap+1,-1));
            for(int p=0;p<n;p++){
                Frontier&f=fs[p];
                if(pass)f.expand(best[p]);
                I keys=pass?f.frontierKeys():f.keys();
                fill(next.begin(),next.end(),-INF);
                for(int k:keys){
                    double u=f.grid[k].u;
                    for(int j=k;j<=cap;j++){
                        double z=cur[j-k]+u;
                        if(z>next[j]+1.e-12){next[j]=z;take[p][j]=k;}
                    }
                }
                swap(cur,next);
            }
            int k=int(max_element(cur.begin(),cur.end())-cur.begin());
            ensure(cur[k]+1.e-8>=known);
            if(pass&&cur[k]<known+1.e-10)break;
            known=cur[k];
            for(int p=n-1;p>=0;p--){
                int id=take[p][k];ensure(id>=0);k-=id;
                best[p]=fs[p].grid[id].list;
            }
            ensure(k==0);
        }
        vector<Block> blocks;
        for(int p=n-1;p>=0;p--){
            const Photo&q=photos[p];
            const Input&x=q.x;
            auto&ids=best[p];
            I count(x.m,0);for(int a:ids)for(int j=x.row[a];j<x.row[a+1];j++)count[x.col[j]]++;
            int old=-1;
            for(int a:ids){
                if(old<0||x.slot[old]!=x.slot[a]){blocks.push_back(Block{p});old=-1;}
                Block&b=blocks.back();
                b.ids.push_back(a);b.bad+=shape.order?(x.tail[a]+q.danger[a]):x.b[a];b.cost+=x.fee[a]+q.move(old,a);
                double g=0;
                for(int j=x.row[a];j<x.row[a+1];j++){int r=x.col[j];g+=x.mass[r]/count[r];}
                b.value+=g/q.d;
                old=a;
            }
        }
        reorder(blocks,B+SW);
        auto merit=[this](const Block&b){
            return b.value/(b.cost+shape.tau*b.bad+1.e-10);
        };
        stable_sort(blocks.begin(),blocks.end(),[&](const Block&a,const Block&b){return merit(a)>merit(b);});
        for(auto&b:blocks){
            auto&x=photos[b.photo].x;
            const double* early=shape.order?x.tail:x.b;
            if(early[b.ids.front()]/x.L[b.ids.front()]>early[b.ids.back()]/x.L[b.ids.back()])reverse(b.ids.begin(),b.ids.end());
            for(int i:b.ids)add(b.photo,i);
        }
        ensure(clock<=B+1.e-7);
    }
    void fill_pass(bool cap){
        // Exact marginal refresh. Cache other-photo maxima until the photo changes.
        struct Best{int a=-1;double dt=0.,u=0.;};
        vector<Best> memo(n);
        for(;;){
            double left=B-clock; int pstar=-1;double record=0.;Best pick;
            if(cap&&left<1.)break;
            for(int p=0;p<n;p++){
                const State&s=states[p];const Photo&q=photos[p];const Input&x=q.x;
                bool cache=last>=0&&last!=p;
                double tmax=cap?min(left,CAP-spent[p]):INF;
                if(tmax<1.)continue;
                Best v;
                if(cache&&memo[p].a>=0&&memo[p].dt<=tmax+EPS&& (cap||memo[p].dt>left+1.e-8))v=memo[p];
                else{
                    double val=q.utility(s.a);
                    for(int i=0;i<x.n;i++)if(s.available(i)){
                        double c=dt(p,i);
                        if(c>tmax+EPS||(!cap&&c<=left+1.e-8))continue;
                        double u=(q.utility(s.add(i))-val)/c;

                        if(u>v.u+1.e-12)v=Best{i,c,u};
                    }
                    if(cache)memo[p]=v;
                }
                if(v.u>record+(shape.mode==1?0.:1.e-12)){record=v.u;pick=v;pstar=p;}
            }
            if(pstar<0)break;
            add(pstar,pick.a);memo[pstar]=Best{};
            if(!cap&&left>=0.)fill(memo.begin(),memo.end(),Best{});
        }
    }
    void run(){
        if(!shape.greedy)form();
        fill_pass(true);fill_pass(false);
    }
};
extern "C" CT_PUBLIC int solveExact48(double cap47,int n,const Input*v,const Shape*opt,int limit,int*out){
    try{
        if(n<1||n>96||limit<1)return -1;
        if(!(cap47>=1. && cap47<=30.))return -4;
        Solver solve(v,n,*opt,cap47);solve.run();
        int k=0;
        for(auto entry:solve.route){
            if(k>=limit)return -2;
            out[2*k]=entry.first;out[2*k+1]=entry.second;k++;
        }
        return k;
    }catch(...){return -3;}
}

// Per-photo conflict and one-sided transition evidence. No origin, name, pixel reference or identity.
extern "C" CT_PUBLIC int solveClosure51(double limitCost,int n,const Input*v,const Shape*opt,int limit,int*out,const double*cues){
    try{
        ensure(n>0 && n<=96 && limit>=1 && limitCost>=1. && limitCost<=30.);
        Solver solve(v,n,*opt,limitCost);
        for(int i=0;i<n;i++){
            double c=cues[2*i],e=cues[2*i+1];
            ensure(c>=0. && e>=0. && c+e<=1.000000001);
            solve.photos[i].conflict=c;solve.photos[i].edge=e;
        }
        solve.run();int j=0;
        for(auto q:solve.route){
            ensure(j<limit);
            out[2*j]=q.first;out[2*j+1]=q.second;j++;
        }
        return j;
    }catch(...){return -3;}
}
// Deterministic inspection API. Production entry above accepts public arrays only.
extern "C" CT_PUBLIC int inspect48(const Input*in,const Shape*cfg,int n,const int*indices,double*out){
    try{
        Photo p(*in,*cfg);State s(p);
        for(int k=0;k<n;k++){
            int i=indices[k];
            ensure(i>=0 && i<in->n);
            s.take(i);
            double row[]={s.a.h,s.a.l,s.a.g,s.a.total,s.a.r,s.a.b,s.a.danger,p.utility(s.a)};
            copy(row,row+8,out+8*k);
        }
        return 0;
    }catch(...){return -1;}
}
