#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <string>

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
constexpr int TILE=16;

__global__ void naive_kernel(const float* a, const float* b, float* c, int n) {
    int i=blockIdx.y*blockDim.y+threadIdx.y;
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || j>=n) return;
    float sum=0.0f;
    for (int k=0;k<n;++k) sum+=a[i*n+k]*b[k*n+j];
    c[i*n+j]=sum;
}

__global__ void shared_kernel(const float* a, const float* b, float* c, int n) {
    __shared__ float as[TILE][TILE], bs[TILE][TILE];
    int x=threadIdx.x,y=threadIdx.y;
    int i=blockIdx.y*TILE+y,j=blockIdx.x*TILE+x;
    float sum=0.0f;
    for (int base=0;base<n;base+=TILE) {
        as[y][x]=(i<n && base+x<n)?a[i*n+base+x]:0.0f;
        bs[y][x]=(base+y<n && j<n)?b[(base+y)*n+j]:0.0f;
        __syncthreads();
        #pragma unroll
        for (int k=0;k<TILE;++k) sum+=as[y][k]*bs[k][x];
        __syncthreads();
    }
    if (i<n && j<n) c[i*n+j]=sum;
}

// 16x16 threads compute a 32x32 tile, four accumulators per thread.
__global__ void register_kernel(const float* a,const float* b,float* c,int n) {
    __shared__ float as[2*TILE][TILE], bs[TILE][2*TILE];
    int x=threadIdx.x,y=threadIdx.y;
    int i0=blockIdx.y*(2*TILE)+y,i1=i0+TILE;
    int j0=blockIdx.x*(2*TILE)+x,j1=j0+TILE;
    float c00=0.0f,c01=0.0f,c10=0.0f,c11=0.0f;
    for (int base=0;base<n;base+=TILE) {
        as[y][x]=(i0<n && base+x<n)?a[i0*n+base+x]:0.0f;
        as[y+TILE][x]=(i1<n && base+x<n)?a[i1*n+base+x]:0.0f;
        bs[y][x]=(base+y<n && j0<n)?b[(base+y)*n+j0]:0.0f;
        bs[y][x+TILE]=(base+y<n && j1<n)?b[(base+y)*n+j1]:0.0f;
        __syncthreads();
        #pragma unroll
        for (int k=0;k<TILE;++k) {
            float a0=as[y][k],a1=as[y+TILE][k];
            float b0=bs[k][x],b1=bs[k][x+TILE];
            c00+=a0*b0; c01+=a0*b1;
            c10+=a1*b0; c11+=a1*b1;
        }
        __syncthreads();
    }
    if(i0<n && j0<n) c[i0*n+j0]=c00;
    if(i0<n && j1<n) c[i0*n+j1]=c01;
    if(i1<n && j0<n) c[i1*n+j0]=c10;
    if(i1<n && j1<n) c[i1*n+j1]=c11;
}

std::vector<double> gpu_bench(const float* a,const float* b,float* c,int n,int kind,int warmup,int repeats) {
    float *da=nullptr,*db=nullptr,*dc=nullptr;
    size_t bytes=size_t(n)*n*sizeof(float);
    check(cudaMalloc(&da,bytes)); check(cudaMalloc(&db,bytes)); check(cudaMalloc(&dc,bytes));
    check(cudaMemcpy(da,a,bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(db,b,bytes,cudaMemcpyHostToDevice));
    dim3 block(TILE,TILE), grid((n+TILE-1)/TILE,(n+TILE-1)/TILE);
    dim3 grid_reg((n+2*TILE-1)/(2*TILE),(n+2*TILE-1)/(2*TILE));
    auto launch=[&] {
        if(kind==0) naive_kernel<<<grid,block>>>(da,db,dc,n);
        else if(kind==1) shared_kernel<<<grid,block>>>(da,db,dc,n);
        else register_kernel<<<grid_reg,block>>>(da,db,dc,n);
        check(cudaGetLastError());
    };
    for(int i=0;i<warmup;++i) launch();
    check(cudaDeviceSynchronize());
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    std::vector<double> times;
    for(int i=0;i<repeats;++i) {
        check(cudaEventRecord(start)); launch(); check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms=0; check(cudaEventElapsedTime(&ms,start,stop)); times.push_back(ms);
    }
    check(cudaMemcpy(c,dc,bytes,cudaMemcpyDeviceToHost));
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
    check(cudaFree(da)); check(cudaFree(db)); check(cudaFree(dc));
    return times;
}
