// Sorted one-stage Taylor mean. Cache PSU offsets and weight sums like Rust.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(void) {
    FILE *in = fopen("input.csv", "r");
    char line[256];
    if (!in || !fgets(line, sizeof line, in)) return 1;
    size_t n = 0;
    while (fgets(line, sizeof line, in)) ++n;
    rewind(in);
    if (!fgets(line, sizeof line, in) || !n) return 1;
    size_t *ends = calloc(n+1, sizeof *ends), *strata = calloc(n+1, sizeof *strata);
    double *w = malloc(n*sizeof *w), *y = malloc(n*sizeof *y);
    double *totals = calloc(n, sizeof *totals), *z = malloc(n*sizeof *z);
    if (!ends || !strata || !w || !y || !totals || !z) return 2;
    size_t k=0, s=0;
    long prev_h=0, prev_id=0;
    for (size_t i=0; i<n; i++) {
        char *p=line;
        if (!fgets(line, sizeof line, in)) return 1;
        long h=strtol(p,&p,10);
        if (*p++!=',') return 1;
        long id=strtol(p,&p,10);
        if (*p++!=',') return 1;
        w[i]=strtod(p,&p);
        if (*p++!=',') return 1;
        y[i]=strtod(p,&p);
        if (!isfinite(w[i]) || w[i]<0 || (i && (h<prev_h || (h==prev_h && id<prev_id)))) return 1;
        if (i && (prev_h!=h || prev_id!=id)) ends[++k]=i;
        if (i && prev_h!=h) strata[++s]=k;
        totals[k]+=w[i];
        prev_h=h;
        prev_id=id;
    }
    ends[++k]=n;
    strata[++s]=k;
    double sw=0;
    for (size_t j=0; j<k; j++) sw+=totals[j];
    for (size_t b=0; b<s; b++) if (strata[b+1]-strata[b]<2) return 1;
    int balanced=1;
    for(size_t j=1;j<k;j++) if(totals[j]!=totals[0]) {balanced=0;break;}
    int equal=1;
    for(size_t i=1;i<n;i++) if (w[i]!=w[0]) {equal=0;break;}
    struct timespec start,end;
    clock_gettime(CLOCK_MONOTONIC_RAW,&start);
    double sum=0;
    for (size_t j=0; j<k; j++) {
        double a[8]={0};
        size_t i=ends[j], stop=ends[j+1];
        double tail=0;
        if (equal) {
            for (; i+8<=stop; i+=8)
                for (int r=0; r<8; r++) a[r]+=y[i+r];
            for (; i<stop; i++) tail+=y[i];
        } else {
            for (; i+8<=stop; i+=8)
                for (int r=0; r<8; r++) a[r]=fma(w[i+r],y[i+r],a[r]);
            for (; i<stop; i++) tail=fma(w[i],y[i],tail);
        }
        double t=(a[0]+a[4]+(a[2]+a[6]))+(a[1]+a[5]+(a[3]+a[7]))+tail;
        if (equal) t*=w[0];
        sum+=t;
        z[j]=t;
    }
    double mean=sum/sw,v=0;
    for (size_t b=0; b<s; b++) {
        size_t lo=strata[b], hi=strata[b+1];
        double m=hi-lo, center=0, ss=0;
        if (!balanced)
            for (size_t j=lo; j<hi; j++) z[j]-=totals[j]*mean;
        double sums[4]={0}, squares[4]={0};
        size_t j=lo;
        for (; j+4<=hi; j+=4)
            for(int r=0; r<4; r++) sums[r]+=z[j+r];
        for(int r=0; r<4; r++) center+=sums[r];
        for(;j<hi;j++) center+=z[j];
        center/=m;
        j=lo;
        for (; j+4<=hi; j+=4)
            for(int r=0; r<4; r++) {
                double d=z[j+r]-center;
                squares[r]=fma(d,d,squares[r]);
            }
        for(int r=0; r<4; r++) ss+=squares[r];
        for(;j<hi;j++) ss+=(z[j]-center)*(z[j]-center);
        v+=ss*m/(m-1);
    }
    double se=sqrt(v)/sw;
    if (!isfinite(mean) || !isfinite(se)) return 1;
    clock_gettime(CLOCK_MONOTONIC_RAW,&end);
    printf("%.17g %.17g %.17g\n",(end.tv_sec-start.tv_sec)*1e3+(end.tv_nsec-start.tv_nsec)*1e-6,mean,se);
    fclose(in);
    free(w); free(y); free(ends); free(strata); free(z); free(totals);
    return 0;
}
