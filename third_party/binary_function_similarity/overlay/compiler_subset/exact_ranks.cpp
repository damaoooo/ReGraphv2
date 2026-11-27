#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>
extern "C" {
void fss_ranks(const uint64_t* words,const int64_t* anchors,const int64_t* positives,const int64_t* negatives,int64_t nq,int64_t nn,int threads,int32_t* ranks){
#pragma omp parallel for num_threads(threads) schedule(static)
 for(int64_t q=0;q<nq;q++){
  auto a=anchors[q],p=positives[q];auto x=words[2*a],y=words[2*a+1];int pd=__builtin_popcountll(x^words[2*p])+__builtin_popcountll(y^words[2*p+1]);int32_t rank=1;
  for(int64_t j=0;j<nn;j++){auto n=negatives[q*nn+j];int d=__builtin_popcountll(x^words[2*n])+__builtin_popcountll(y^words[2*n+1]);rank+=d<pd;}ranks[q]=rank;
 }
}
void catalog_ranks(const int64_t* offsets,const uint64_t* values,const int64_t* token_offsets,const int32_t* tokens,const int64_t* inv_offsets,const int32_t* inv_rows,int64_t nf,const int64_t* anchors,const int64_t* positives,const int64_t* negatives,int64_t nq,int64_t nn,int threads,int32_t* ranks){
#pragma omp parallel num_threads(threads)
 {
  std::vector<uint16_t> counts(nf,0);std::vector<int32_t> touched;touched.reserve(nf);
  auto intersect=[&](int64_t a,int64_t b){auto i=offsets[a],j=offsets[b];int k=0;while(i<offsets[a+1]&&j<offsets[b+1]){if(values[i]<values[j])i++;else if(values[j]<values[i])j++;else{k++;i++;j++;}}return k;};
#pragma omp for schedule(dynamic,8)
  for(int64_t q=0;q<nq;q++){
   int64_t a=anchors[q],p=positives[q],na=offsets[a+1]-offsets[a],np=offsets[p+1]-offsets[p];int64_t visits=0;
   for(auto j=token_offsets[a];j<token_offsets[a+1];j++){auto t=tokens[j];visits+=inv_offsets[t+1]-inv_offsets[t];}
   bool inverted=visits < nn*128;
   if(inverted){for(auto j=token_offsets[a];j<token_offsets[a+1];j++){auto t=tokens[j];for(auto k=inv_offsets[t];k<inv_offsets[t+1];k++){auto f=inv_rows[k];if(counts[f]++==0)touched.push_back(f);}}}
   int64_t ip=inverted?counts[p]:intersect(a,p),pd=na+np-ip;int32_t rank=1;
   for(int64_t j=0;j<nn;j++){auto n=negatives[q*nn+j];int64_t in=inverted?counts[n]:intersect(a,n),nd=na+offsets[n+1]-offsets[n]-in;rank+=in*pd>ip*nd;}
   ranks[q]=rank;
   if(inverted){for(auto f:touched)counts[f]=0;touched.clear();}
  }
 }
}
}
