// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Host-only NCCL communicator, symmetric windows and checked CE source packing.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nccl.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>
#if NCCL_VERSION_CODE < NCCL_VERSION(2, 28, 0)
#error "Virtual EP AllGather requires NCCL headers >= 2.28"
#endif
namespace py = pybind11;
namespace {
void* nccl_library() {
  static void* lib = [] { auto p=dlopen("libnccl.so.2",RTLD_NOW|RTLD_LOCAL);
    if (!p) throw std::runtime_error("Cannot load the runtime NCCL library"); return p; }();
  return lib;
}
template<class F> F symbol(const char* name) {
  auto p=dlsym(nccl_library(),name);
  if (!p) throw std::runtime_error(std::string("Missing NCCL runtime entrypoint: ")+name);
  return reinterpret_cast<F>(p);
}
void checked(ncclResult_t result) {
  if (result!=ncclSuccess) throw std::runtime_error(symbol<decltype(&ncclGetErrorString)>("ncclGetErrorString")(result));
}
void range(uint64_t pointer,uint64_t bytes,uint64_t base,uint64_t size) {
  if (!bytes || pointer<base || pointer-base>size || bytes>size-(pointer-base))
    throw std::invalid_argument("Virtual EP copy exceeds its registered allocation");
}
using Copy=int(*)(uint64_t,uint64_t,size_t,void*);
Copy copier() {
  static auto fn=[] { auto lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
    if (!lib) throw std::runtime_error("Cannot load CUDA driver");
    auto p=dlsym(lib,"cuMemcpyDtoDAsync_v2");
    if (!p) throw std::runtime_error("Missing CUDA peer-copy entrypoint"); return reinterpret_cast<Copy>(p); }();
  return fn;
}
}
int runtime_version() { int v=0;checked(symbol<decltype(&ncclGetVersion)>("ncclGetVersion")(&v));return v; }
py::bytes unique_id() { ncclUniqueId id;checked(symbol<decltype(&ncclGetUniqueId)>("ncclGetUniqueId")(&id));return py::bytes(reinterpret_cast<char*>(&id),sizeof(id)); }
struct Communicator {
  ncclComm_t comm=nullptr;
  ncclWindow_t source_window=nullptr,output_window=nullptr;
  uint64_t source,output,source_bytes,output_bytes;
  int size,rank;bool zero,closed=false,exchange;
  Communicator(const py::bytes& bytes,int n,int r,bool z,uint64_t src,uint64_t dst,uint64_t count,uint64_t recv_bytes=0)
      :source(src),output(dst),source_bytes(count),output_bytes(recv_bytes ? recv_bytes : count*uint64_t(n)),
       size(n),rank(r),zero(z),exchange(recv_bytes!=0) {
    std::string raw=bytes;
    if (n<2 || r<0 || r>=n || !src || !dst || !count || (!exchange && output_bytes/count!=uint64_t(n)) || raw.size()!=sizeof(ncclUniqueId))
      throw std::invalid_argument("Invalid VEP NCCL topology, window or unique ID");
    if (runtime_version()<22800) throw std::runtime_error("Virtual EP AllGather requires NCCL runtime >=2.28");
    ncclUniqueId id;std::copy(raw.begin(),raw.end(),reinterpret_cast<char*>(&id));
    ncclConfig_t cfg=NCCL_CONFIG_INITIALIZER;
    if (zero) cfg.CTAPolicy=NCCL_CTA_POLICY_ZERO;
    checked(symbol<decltype(&ncclCommInitRankConfig)>("ncclCommInitRankConfig")(&comm,n,id,r,&cfg));
    checked(symbol<decltype(&ncclCommWindowRegister)>("ncclCommWindowRegister")(comm,reinterpret_cast<void*>(source),source_bytes,&source_window,NCCL_WIN_COLL_SYMMETRIC));
    checked(symbol<decltype(&ncclCommWindowRegister)>("ncclCommWindowRegister")(comm,reinterpret_cast<void*>(output),output_bytes,&output_window,NCCL_WIN_COLL_SYMMETRIC));
  }
  void enqueue(uint64_t src,uint64_t dst,uint64_t count,uint64_t stream) {
    if (closed || exchange || src!=source || dst!=output || count!=source_bytes || !stream)
      throw std::invalid_argument("Stale or foreign virtual EP AllGather buffers");
    checked(symbol<decltype(&ncclAllGather)>("ncclAllGather")(
      reinterpret_cast<void*>(src),reinterpret_cast<void*>(dst),count,ncclUint8,comm,reinterpret_cast<cudaStream_t>(stream)));
  }
  // The two projections use disjoint source offsets and one serialized receive window.
  void exchange_grad(uint64_t src,uint64_t dst,uint64_t bytes,uint64_t stream) {
    if (closed || !exchange || dst!=output || bytes%size || !stream)
      throw std::invalid_argument("Invalid virtual EP gradient AllToAll");
    range(src,bytes,source,source_bytes);
    range(dst,bytes,output,output_bytes);
    using AllToAll = ncclResult_t(*)(const void*,void*,size_t,ncclDataType_t,ncclComm_t,cudaStream_t);
    checked(symbol<AllToAll>("ncclAlltoAll")(
        reinterpret_cast<const void*>(src),reinterpret_cast<void*>(dst),bytes/size,
        ncclUint8,comm,reinterpret_cast<cudaStream_t>(stream)));
  }
  void close() {
    if (closed) return;
    if (source_window) {checked(symbol<decltype(&ncclCommWindowDeregister)>("ncclCommWindowDeregister")(comm,source_window));source_window=nullptr;}
    if (output_window) {checked(symbol<decltype(&ncclCommWindowDeregister)>("ncclCommWindowDeregister")(comm,output_window));output_window=nullptr;}
    if (comm) {checked(symbol<decltype(&ncclCommDestroy)>("ncclCommDestroy")(comm));comm=nullptr;}
    closed=true;
  }
};
void pack(const std::vector<std::array<uint64_t,7>>& spans,uint64_t stream) {
  auto copy=copier();
  for (const auto& s:spans) {
    range(s[0],s[2],s[3],s[4]);range(s[1],s[2],s[5],s[6]);
  }
  for (const auto& s:spans) {
    int result=copy(s[0],s[1],s[2],reinterpret_cast<void*>(stream));
    if (result) throw std::runtime_error("VEP source pack failed with CUDA error "+std::to_string(result));
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("version",&runtime_version);m.def("unique_id",&unique_id);
  m.def("pack",&pack,py::call_guard<py::gil_scoped_release>());
  py::class_<Communicator>(m,"Communicator")
    .def(py::init<const py::bytes&,int,int,bool,uint64_t,uint64_t,uint64_t>())
    .def(py::init<const py::bytes&,int,int,bool,uint64_t,uint64_t,uint64_t,uint64_t>())
    .def("exchange_grad",&Communicator::exchange_grad,py::call_guard<py::gil_scoped_release>())
    .def("enqueue",&Communicator::enqueue,py::call_guard<py::gil_scoped_release>())
    .def("close",&Communicator::close,py::call_guard<py::gil_scoped_release>())
    .def_readonly("zero_cta_requested",&Communicator::zero);
}
