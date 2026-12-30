from pathlib import Path
import re,sys
p=Path(__file__).parent
s=Path(sys.argv[1]).read_text()
a=s.index('  for (; it < maxit;',s.index('static int pcg_gpu'))
b=s.index('  CK(cudaEventRecord(e1)',a)
s=s[:a]+'  graph_solve(g,maxit,rz,nb,tol,it);'+chr(10)+s[b:]
s=s.replace('cudaMalloc(&g.red, 8)','cudaMalloc(&g.red, 7*sizeof(double))').replace('    gpu_free(g);','    CK(cudaGraphExecDestroy(plan)); plan=nullptr; gpu_free(g);')
s=s.replace('if (r >= warmup) { tw.push_back','if (!(true_rel_residual(m,xg)<=tol)) std::exit(7); if (r >= warmup) { tw.push_back')
assert '7*sizeof(double)' in s and 'cudaGraphExecDestroy' in s and 'std::exit(7)' in s
g=(p/'graph.inc').read_text()
f=(p/'part.inc').read_text()+g[g.index('__global__ void stepB'):].replace('s[0]=s[2];','s[0]=s[2];s[1]=0;s[2]=0;').replace('if(s[3]<=s[4])s[6]=1;','if(s[3]<=s[4])s[6]=1; s[3]=0;')
f=re.sub(r'   CK\(cudaMemsetAsync[\s\S]*?   stepB<<<','   product<<<gs,256,0,q>>>(g);stepA<<<gs,256,0,q>>>(g);stepB<<<',f)
(p/'fused.inc').write_text(f)
for name,inc in [('graph',g),('fused',f)]:
 (p/(name+'.cu')).write_text(s.replace('static void gpu_alloc',inc+'static void gpu_alloc'))
