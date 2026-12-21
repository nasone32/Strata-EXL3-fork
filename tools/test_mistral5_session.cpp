#include "strata/core/conversation_file.hpp"
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace {
constexpr int cudaSuccess=0, cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2;
int cudaSetDevice(int) { return 0; }
int cudaMemcpy(void* dst,const void* src,size_t n,int) { std::memcpy(dst,src,n); return 0; }
int cudaMemcpyAsync(void* dst,const void* src,size_t n,int kind,int) { return cudaMemcpy(dst,src,n,kind); }
#define CK(expr) do { if ((expr)!=0) throw std::runtime_error("copy failed"); } while(0)
struct Fixture {
    struct {
        std::string model_dir;
        int dim=2,n_vocab=16,n_gdp=1,n_dsa=1,kv_heads=1,head_dim=4,idx_dim=2,
            gdp_heads=1,gdp_dk=1,gdp_dv=1,gdp_conv=2,gdp_nh=1,image_token_id=3;
    } cfg;
    struct { std::vector<std::pair<int,std::string>> weight_map() { return {{0,"weights"}}; } } ck;
    struct { bool loaded=true; int dev=1; } mtp;
    int max_ctx=16, kv_resident=0, parallel_slots=1;
    bool kv_q8=false, enough=true;
    size_t ram_floor=0, conv_cache_bytes_=1;
    std::vector<int> blocks{1,2};
    struct M5Checkpoint {
        std::vector<int32_t> ids;
        std::vector<std::pair<int32_t,uint64_t>> imgs;
        std::vector<float> gdp_data, mtp_last_h;
        bool mtp_valid=false;
        bool pinned=false;
    } state;
    struct Parked { size_t bytes=1; std::vector<M5Checkpoint> checks; };
    std::vector<Parked> conv_cache_{Parked{}};
    struct Slot {
        struct Layer {
            int dev=0;
            uint8_t q8_k[64]{},q8_v[64]{},q8_idx[64]{},kcache[64]{},vcache[64]{},idx_kcache[64]{},
                    gtt_k_host[64]{},gtt_v_host[64]{};
        }; std::array<Layer,1> dsa;
        uint8_t mtp_q8_k[64]{},mtp_q8_v[64]{},mtp_q8_idx[64]{},mtp_kcache[64]{},mtp_vcache[64]{},
                mtp_idx_kcache[64]{},mtp_gtt_k_host[64]{},mtp_gtt_v_host[64]{};
        std::vector<int32_t> held_ids{1,3,3,4};
        std::vector<std::pair<int32_t,uint64_t>> held_imgs{{1,456}};
        bool held_mtp_valid=true;
        std::vector<M5Checkpoint> checks;
    } slots_[1];
    size_t conv_kv_row_bytes() { return 4; }
    size_t conv_idx_row_bytes() { return 2; }
    size_t gdp_pack_floats() { return 3; }
    bool ram_fits(size_t) { return enough; }
    int stream_of_dev(int d) { return d; }
    void sync_all_devs() {}
    int installs=0, refreshes=0;
    void reset_slot(int,bool) { ++installs; }
    void refresh_kv_ring(int,int) { ++refreshes; }
    void restore_gdp_from_checkpoint(int,const M5Checkpoint& c) { state=c; }
    M5Checkpoint capture_checkpoint(int,const auto& ids,const auto& imgs,bool draft,bool) {
        return {ids,imgs,{1,2,3},draft ? std::vector<float>{4,5} : std::vector<float>{},draft};
    }
#include "../src/mistral5/m5_session.inc"
};
}

int main(int argc,char** argv) {
    assert(argc==2);
    const std::string dir=argv[1], file=dir+"/session file";
    assert(std::filesystem::is_empty(dir));
    for (auto name:{"config.json","model.safetensors.index.json","tekken.json","weights"})
        std::ofstream(dir+"/"+name)<<name;
    for (int mode:{0,1,2}) {
        Fixture f;
        f.session_disk_floor=0;
        f.cfg.model_dir=dir;
        f.kv_q8=mode>0;
        f.kv_resident=mode==2?2:0;
        auto& sl=f.slots_[0];
        sl.held_mtp_valid=mode!=0;
        sl.checks.push_back({{1},{},{7,8,9},{},false});
        auto layers=f.session_layers(4,sl.held_mtp_valid);
        int tag=0;
        for (auto layer:layers) for (auto p:layer) if (p.bytes) std::memset(p.ptr,++tag,p.bytes);
        f.disk_session(true,file);
        assert(std::filesystem::file_size(file)>0);
        for (auto layer:layers) for (auto p:layer) if (p.bytes) std::memset(p.ptr,0,p.bytes);
        sl.held_ids.clear(); sl.held_imgs.clear(); sl.checks.clear();
        f.enough=false;
        f.disk_session(false,file);
        assert(!f.installs);
        f.enough=true;
        f.disk_session(false,file);
        assert(f.installs==1 && f.refreshes==(mode==2));
        assert(sl.held_ids.size()==4 && sl.held_imgs.at(0).second==456);
        assert(sl.checks.at(0).gdp_data.at(1)==8);
        assert(f.state.gdp_data.at(2)==3 && (!mode || f.state.mtp_last_h.at(1)==5));
        tag=0;
        for (auto layer:layers) for (auto p:layer) if (p.bytes) {
            ++tag;
            for (size_t i=0;i<p.bytes;++i) assert(p.ptr[i]==tag);
        }
        ++f.max_ctx;
        f.disk_session(false,file);
        --f.max_ctx;
        std::filesystem::resize_file(file,44);
        f.disk_session(false,file);
        assert(f.installs==1);
        f.enough=false; f.session_reclaim=true;
        f.disk_session(true,file);
        assert(f.conv_cache_.empty() && std::filesystem::file_size(file)==44);
    }
}
