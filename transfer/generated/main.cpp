// ScopeX28. One RTL top, separate cold CTA resets, a cache per channel.
// Compile with GNU/Clang, -ffp-contract=off. Require little-endian IEEE float.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "verilated.h"
#include "Vgridsim_top.h"
#include "kernel.hpp"
using U=uint32_t;
using U64=uint64_t;
using std::string;
static int pos=-1, cycle=-1, curarm=-1, mode=-1;
static void check(bool ok,const char *why){
    if(!ok) {fprintf(stderr,"FAIL %s site=%d arm=%d config=%d cycle=%d\n",why,pos,curarm,mode,cycle);exit(3);}
}
static std::vector<U> readbin(string path,int count){
    std::ifstream f(path,std::ios::binary);
    std::vector<U> v(count);
    check(bool(f.read(reinterpret_cast<char*>(v.data()),4*count)) && f.peek()==EOF,"invalid binary tensor");
    return v;
}
static float fp(U w){return std::bit_cast<float>(w);}
static U u32(float x){return std::bit_cast<U>(x);}
static int addr(int site,int w,int lane){
    return lane>=25 ? 28*32 + (lane-25) : ((site/2)*2+lane/5)*32 + 12*(site%2) + 2*w + lane%5;
}
struct Inputs {
    std::vector<U> a,k,r;
    Inputs(const string &dir): a(readbin(dir+"/maps.f32",2400*576)),
         k(readbin(dir+"/filters.f32",240*25)),r(readbin(dir+"/reference.f32",2400*144)){}
    U value(int z,int idx)const{
        int i=idx/32-2,j=idx%32-2;
        return (i<0 || j<0 || i>=24 || j>=24) ? 0 : a[z*576+i*24+j];
    }
};
struct Tile {
    U strip[75],records[6][32],out[6],support=0,sig=0;
    Tile(const Inputs& in,int t){
        int z=t/24,s=t%24;
        for(int r=0;r<5;++r) for(int c=0;c<15;++c){
            U v=in.value(z,(2*(s/2)+r)*32+12*(s%2)+c);
            strip[15*r+c]=v;
            if(v){
                if(c<=1)sig|=1;
                if(c>=13)sig|=64;
                for(int j=1;j<6;++j) if(c>=2*j && c<=2*j+2) sig|=1<<j;
            }
        }
        for(int i=0;i<6;i++){
            float y=0;
            for(int j=0;j<32;j++){
                U value=(j<25)?strip[(j/5)*15+2*i+j%5]:0;
                check(value==in.value(z,addr(s,i,j)),"physical alias");
                records[i][j]=value;
                if(value) support|=1<<i;
                if(j<25) y=y+fp(value)*fp(in.k[z%240*25+j]);
            }
            out[i]=in.r[6*t+i];
            check(out[i]==u32(y),"independent FP32 convolution");
        }
        check(support==((sig|(sig>>1))&63),"signature reconstruction");
    }
};
struct Cache {
    // 64 B lines, 16 sets, 4 ways. One lookup per slot per tick.
    // Fills complete at their scheduled time even under return contention.
    int lines[16][4],ages[16][4],age,evicts;
    void reset(){
        age=evicts=0;
        for(int j=0;j<16;++j)for(int i=0;i<4;++i){lines[j][i]=-1;ages[j][i]=0;}
    }
    bool touch(int line){
        int set=line%16;
        for(int i=0;i<4;++i) if(lines[set][i]==line) {ages[set][i]=++age;return true;}
        return false;
    }
    void fill(int line){
        int set=line%16;
        check(!touch(line),"duplicate fill");
        int i=int(std::min_element(ages[set],ages[set]+4)-ages[set]);
        evicts+=lines[set][i]!=-1;
        lines[set][i]=line;ages[set][i]=++age;
    }
    U64 resident()const{
        U64 b=0;
        for(int j=0;j<16;j++)for(int i=0;i<4;i++) if(lines[j][i]>=0)b|=1ULL<<lines[j][i];
        return b;
    }
    static U64 prefix(int s){
        U64 m=0;
        for(int k=0;k<s;k++){
            m|=1ULL<<56;
            for(int row=k/2*2;row<k/2*2+5;row++){
                m|=1ULL<<(2*row);
                if(k&1)m|=1ULL<<(2*row+1);
            }
        }
        return m;
    }
    void setup(int s){
        reset();
        const U64 m=prefix(s);
        for(int line=0;line<57;line++) if((m>>line)&1)fill(line);
    }
};
struct Pending {bool live=false,fill=false;int due=-1,line=-1;U logical=0;};
struct Stats{
    int ticks=0,producer=0,queries=0,word=-1,issued=0,wb=0,merges=0,hits=0,misses=0;
    int overlap=0,both=0,wait=0,answer=-1,paid=-1,clash=0,commits=0,next_after=-1;
    U trace=2166136261u;
    char order[7]="------";
    int grant[6]={},last[6]={},first[6]={}; U stored[6]={};
    void hash(U v){trace=(trace^v)*16777619u;}
    void emit(FILE *f,const Tile& inp,int key,int ord){
        fprintf(f,"%d,%d,%d,%u,%u,%d,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%08x",
              pos,key,ord,inp.sig,inp.support,word,queries,producer,order,ticks,commits,
              hits,misses,merges,overlap,both,wait,answer,paid,next_after,clash,wb,trace);
        for(int k=0;k<6;k++)fprintf(f,",%d",grant[k]);
        for(int k=0;k<6;k++)fprintf(f,",%d",last[k]);
        for(int k=0;k<6;k++)fprintf(f,",%08x",stored[k]);
        for(int k=0;k<6;k++)fprintf(f,",%d",first[k]);
        fputc('\n',f);
    }
};
static constexpr char header[]="pos,key,perm,signature,support,word,queries,producer,order,grid,commits,hits,misses,merges,two_slots,two_pending,wait_open,answer,paid,next_grant,contention,writebacks,trace,grant0,grant1,grant2,grant3,grant4,grant5,done0,done1,done2,done3,done4,done5,y0,y1,y2,y3,y4,y5,read0,read1,read2,read3,read4,read5";
struct Machine{
    VerilatedContext ctx;
    std::unique_ptr<Vgridsim_top> u;
    Vgridsim_top &t;
    int filter=-1;
    const Inputs &data;
    Cache cache{};
    explicit Machine(const Inputs& in):u(new Vgridsim_top{&ctx}),t(*u),data(in){
        t.clk=t.rst_n=t.imem_we=t.param_we=t.f_valid=0;
        t.f_pixel=t.x_ack=t.x_rdata=t.x_arm=t.x_direct=t.x_dual=0;
        for(int i=0;i<3;i++)t.ctl[i]=t.ctaid_x[i]=t.gmem_rdata[i]=0;
        t.ntid_x=192;t.stride=64;t.nctaid_x=1;t.smem_bytes=256;t.code_words=std::size(fw);
        t.imem_wdata=0;t.imem_waddr=0;t.param_waddr=0;t.param_wdata=0;
        for(int i=0;i<4;i++)step();
        cache.reset();
    }
    void step(){t.clk=0;t.eval();t.clk=1;t.eval();}
    void stage(int ch){
        if(ch==filter)return;
        // Program staging occurs outside the measured CTA, as in DOT.
        U64 words[std::size(fw)];std::copy_n(fw,std::size(fw),words);
        for(int j=0;j<25;j++){
            check(words[wi[j]]==0x04000f0000000000ULL,"nonempty coefficient");
            words[wi[j]]|=U64(data.k[25*ch+j])<<8;
            check(U(words[wi[j]]>>8)==data.k[25*ch+j],"coefficient insertion");
        }
        t.imem_we=1;
        for(int i=0;i<int(std::size(fw));i++){
            t.imem_wdata=words[i];t.imem_waddr=i;step();
        }
        t.imem_we=0;filter=ch;
    }
    Stats run(const Tile& tile,int id,int conf,int arm,U perm=0){
        pos=id;curarm=arm;mode=conf;
        const int s=id%24, z=id/24;
        const bool cached=conf&1, dual=conf&2;
        Stats a;
        t.ctl[0]=0;t.f_valid=0;t.rst_n=0;t.x_arm=arm;t.x_dual=dual;t.x_direct=perm;t.x_ack=0;
        step();step();
        t.rst_n=1;step();stage(z%240);
        check(t.x_slots==0 && !t.x_req && !t.f_done && !(t.stat[0]&7),"fresh reset");
        if(cached)check(cache.resident()==Cache::prefix(s),"entry cache");
        if(arm<3){
            t.f_valid=1;
            for(int i=0;i<75;++i){t.f_pixel=tile.strip[i];step();}
            t.f_valid=0;t.f_pixel=0;
            int n=75;
            // Enqueue the CTA on the launch-byte transfer tick.
            while(!t.f_done){t.ctl[0]=t.f_word==255 ? 0 : 2;step();n++;check(n<85,"sender timeout");}
            check(t.ctl[0]==2,"enqueue");
            a.producer=n;a.queries=t.f_queries;a.word=t.f_word;
            check(n==77+a.queries && t.f_activity==tile.support && a.word<(arm==2?11:8),"sender check");
        }else { t.ctl[0]=2;step(); }
        t.ctl[0]=1;
        Pending p[2]{};
        int rr=0,nrd=0,nwr=0,waiting=-1;
        U written=0,granted=0,writeData=0;
        int writeWarp=-1,counts[6]={};
        bool wasPaid=false;
        for(cycle=1;cycle<=40000;cycle++){
            // Outputs at the preceding rising edge hold the next requests.
            t.ctl[0]=(cycle==1);t.x_ack=0;
            a.overlap+=t.x_slots==3;
            a.wait+=t.x_reserved;
            if(t.x_wb)a.wb++;
            int req=t.x_req;
            if(req||p[0].live||p[1].live){
                for(int i=0;i<2;i++){
                    if(p[i].live && p[i].fill && p[i].due==cycle){
                        cache.fill(p[i].line);p[i].fill=false;
                    }
                }
                for(int i=0;i<2;i++){
                    if(!((req>>i)&1)){check(!p[i].live,"withdrawn request");continue;}
                    const U logical=i?t.x_addr1:t.x_addr0;
                    auto &x=p[i];
                    if(x.live){check(x.logical==logical,"changed request");continue;}
                    check(logical>=65536 && logical<65536+768 && !(logical&3),"load address");
                    int idx=(logical-65536)/4, w=idx>>5,l=idx&31;
                    check((granted>>w)&1 && counts[w]==l,"load order");
                    if(!l)a.first[w]=cycle;
                    const int ph=addr(s,w,l);
                    x.logical=logical;x.live=true;x.line=ph/16;x.fill=false;
                    const auto &other=p[i^1];
                    if(!cached){x.due=cycle+80;}
                    else if(cache.touch(x.line)){x.due=cycle+4;a.hits++;}
                    else if(other.live && other.fill && other.line==x.line){
                        x.due=other.due;a.merges++;
                    } else {x.fill=true;x.due=cycle+80;a.misses++;}
                    check(x.due>cycle,"response without delay");
                }
                a.both+=p[0].live && p[1].live;
                bool due[]={p[0].live&&p[0].due<=cycle,p[1].live&&p[1].due<=cycle};
                if(due[0]&&due[1])a.clash++;
                if(due[0]||due[1]){
                    int i=due[rr]?rr:1-rr;
                    auto &x=p[i];int idx=(x.logical-65536)/4,w=idx>>5,l=idx&31;
                    t.x_rdata=data.value(z,addr(s,w,l));t.x_ack=1<<i;
                    check(tile.records[w][l]==t.x_rdata && !x.fill && counts[w]==l,"response mismatch");
                    ++counts[w];if(l==31)a.last[w]=cycle;
                    a.hash(cycle);a.hash(x.logical);a.hash(t.x_rdata);
                    ++nrd;x.live=false;rr=i^1;
                }
            }
            const U st=t.stat[0];
            if(st&4){
                check((st&0x3c)==12 && (st&0xf00)==0xf00 && nrd==192 && !t.x_slots,"store protocol");
                const U logical=t.gmem_addr[0];
                check(!t.gmem_addr[1] && logical>=0xc00000 && logical<0xc00018 && !(logical&3),"store address");
                int w=(logical-0xc00000)/4;
                if(waiting<0){waiting=cycle+16;writeWarp=w;writeData=t.gmem_wdata[0];}
                check(w==writeWarp && writeData==t.gmem_wdata[0],"store stability");
                if(waiting==cycle){
                    if((written>>w)&1 || writeData!=tile.out[w]){
                        fprintf(stderr,"output %d %08x vs %08x\n",w,writeData,tile.out[w]);
                        check(false,"wrong store");
                    }
                    a.stored[w]=writeData;written|=1<<w;nwr++;t.ctl[0]|=4;waiting=-1;
                    a.hash(cycle);a.hash(logical);a.hash(writeData);
                }
            } else check(waiting<0,"store withdrawn");
            t.clk=0;t.eval();
            const bool pay=t.x_paid;
            if(pay){check(!wasPaid && arm<=1 && t.x_hold,"paid event");a.paid=cycle;wasPaid=true;}
            if(t.x_issue){
                int w=t.x_id;
                check(w<6 && !((granted>>w)&1) && !t.x_hold && a.issued<6 && (!pay),"duplicate/early grant");
                if(wasPaid && a.next_after<0)a.next_after=cycle;
                granted|=1<<w;a.order[a.issued++]=char('0'+w);a.grant[w]=cycle;
                a.hash(cycle);a.hash(w);
            }
            t.clk=1;t.eval();
            if(pay){a.answer=t.x_answer;check(a.answer==int((tile.sig>>2)&1),"reply differs from raw overlap");}
            if(t.stat[0]&0xff0000){fprintf(stderr,"pc=%u code=%u\n",t.err_pc[0],t.stat[0]>>16);check(false,"core error");}
            if(t.stat[0]&2){a.ticks=cycle;break;}
        }
        if(!a.ticks){fprintf(stderr,"order=%s read=%d written=%d slots=%d\n",a.order,nrd,nwr,t.x_slots);}
        check(a.ticks>0 && t.cycle_count[0]+1==U(a.ticks),"timeout or counter");
        check(nrd==192 && nwr==6 && written==63 && granted==63 && a.wb==6 && !t.x_req && !t.x_slots,"incomplete grid");
        for(int i=0;i<6;++i)check(counts[i]==32 && a.grant[i]<a.last[i],"missing read");
        check(!cached || (a.hits+a.merges+a.misses==192 && !cache.evicts && cache.resident()==Cache::prefix(s+1)),"exit cache");
        check(dual || (a.both==0 && a.overlap==0),"single slot violation");
        check((a.answer!=-1)==bool(t.x_need) && (a.paid<0 || a.next_after>a.paid),"late reply");
        a.commits=t.inst_count[0];
        return a;
    }
    ~Machine(){t.final();}
};
int main(int argc,char**argv){
    if(argc!=10){fprintf(stderr,"ARGS case_dir out_path conf arm first end reversed perm_first perm_end\n");return 1;}
    static_assert(std::endian::native==std::endian::little);
    const Inputs data(argv[1]);
    FILE *f=fopen(argv[2],"wx");check(f,"new output required");fprintf(f,"%s\n",header);
    int conf=atoi(argv[3]), arm=atoi(argv[4]), start=atoi(argv[5]),end=atoi(argv[6]),rev=atoi(argv[7]),p0=atoi(argv[8]),p1=atoi(argv[9]);
    check(conf>=0 && conf<=3 && arm>=0 && arm<=3 && start>=0 && end>start,"range");
    Machine m(data);
    if(arm==3){
        check(p0>=0 && p0<p1 && p1<=720 && end<=57600,"direct orders");
        std::array<int,6> seq{0,1,2,3,4,5};
        for(int j=0;j<end-start;++j){
            int t=rev?end-j-1:start+j;
            const Tile v(data,t);int s=t%24;
            int key=(conf&1)?std::min(s,2+(s%2)):0;
            std::iota(seq.begin(),seq.end(),0);
            for(int k=0;k<p1;k++){
                if(k>=p0){
                    U direct=0;for(int l=0;l<6;l++)direct|=seq[l]<<(4*l);
                    m.cache.setup(s);
                    auto a=m.run(v,t,conf,arm,direct);
                    for(int l=0;l<6;l++)check(a.order[l]=='0'+seq[l],"wrong oracle order");
                    a.emit(f,v,key,k);
                }
                std::next_permutation(seq.begin(),seq.end());
            }
        }
    }else{
        check(end<=2400,"channel bound");
        for(int j=0;j<end-start;++j){
            int z=rev?end-j-1:start+j;
            m.cache.reset();
            for(int s=0;s<24;s++){
                int t=z*24+s;
                Tile v(data,t);
                auto a=m.run(v,t,conf,arm);
                a.emit(f,v,(conf&1)?std::min(s,2+s%2):0,-1);
            }
        }
    }
    check(!ferror(f)&&fclose(f)==0,"write failure");
    return 0;
}
