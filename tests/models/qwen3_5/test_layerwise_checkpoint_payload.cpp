#include "models/qwen3_5/program/storage/kvmem_snapshot.h"
#include "models/qwen3_5/program/storage/layerwise_source.h"
#include "kvmem/spill_io.hpp"
#include <filesystem>
#include <array>
#include <iostream>
#include <stdexcept>

using namespace ninfer::models::qwen3_5;
using namespace ninfer::models::qwen3_5::detail;
namespace {
void check(bool condition,const char* message) {if (!condition) throw std::runtime_error(message);}
struct Checkpoint {
    std::shared_ptr<const NativeCanonicalHistoryVersion> canonical_source;
    std::shared_ptr<const kvmem::KvSnapshot> kv_snapshot;
    std::vector<std::uint32_t> prefix;
    kvmem::CheckpointIdentity identity;
    struct Views {
        std::uint64_t source_epoch=0;
        bool active() const {return source_epoch!=0;}
    } layer_views;
};
void canonical_owner(bool cold) {
    auto disk=cold?std::make_shared<kvmem::SpillFile>(std::filesystem::temp_directory_path(),4096):nullptr;
    kvmem::HostKvStorage storage(64,disk);
    auto account=std::make_shared<NativeSourceVersionAccount>(1<<20);
    {
        std::array<std::uint8_t,16> bytes{};bytes.fill(17);
        auto active=storage.allocate(bytes.size(),bytes.data());active.seal();
        auto source=std::make_shared<NativeCanonicalHistoryVersion>();
        source->descriptor.layout.format="fixture.native";source->descriptor.layout.version=1;
        source->descriptor.layout.record_bytes=16;source->descriptor.layout.block_tokens=64;
        source->frontier=64;source->epoch=5;source->accepted.valid=true;
        source->accepted.frontier=64;source->accepted.session={7,1};
        source->records.push_back(active.fork());source->valid_tokens.push_back(64);
        auto means=std::make_shared<kvmem::RawKvStore>(kvmem::RawKvStoreConfig{
            .n_layer=1,.n_embd_k=1,.n_embd_v=1,.block_tokens=64});
        std::array<float,64> keys{};keys.fill(.25f);means->write_layer_mean_k(0,64,0,keys.data());
        source->mean_index=means;source->charge=account->reserve(source->metadata_bytes());source->validate();
        Checkpoint cp;cp.canonical_source=source;cp.prefix.resize(64);
        cp.identity.backend=source->descriptor.identity;cp.identity.layout=source->descriptor.layout;
        cp.identity.stamp=source->accepted;cp.layer_views.source_epoch=5;
        if(cold) {active={};storage.trim(0);check(storage.charged_bytes()==0,"fixture did not become cold");}
        const auto reads=disk?disk->stats().read_bytes:0;
        check(kvmem_checkpoint_payload_covers(cp,1,16),"canonical checkpoint was not eligible");
        check(!kvmem_checkpoint_payload_covers(cp,2,16),"wrong page frontier was accepted");
        check(!kvmem_checkpoint_payload_covers(cp,1,32),"wrong record geometry was accepted");
        cp.layer_views.source_epoch=6;
        check(!kvmem_checkpoint_payload_covers(cp,1,16),"stale layer provenance was accepted");
        cp.layer_views.source_epoch=5;
        auto branch=cp;branch.identity.stamp.session={99,2};
        check(kvmem_checkpoint_payload_covers(branch,1,16),"new branch lost the immutable origin's eligibility");
        check(same_kvmem_checkpoint_payload(cp,branch),"fork changed immutable payload identity");
        check(kvmem_checkpoint_payload_pages(cp)==1 && kvmem_checkpoint_payload_bytes(cp)==16,"immutable extent changed");
        auto record=kvmem_checkpoint_payload_record(cp,0);
        check(record && !kvmem_checkpoint_payload_record(cp,1),"record lookup exceeded immutable coverage");
        std::size_t charged=0;const void* identity=nullptr;
        account_kvmem_checkpoint_payload(cp,[&](const void* id,std::size_t count){identity=id;charged+=count;});
        check(charged==16 && identity==record.storage_identity(),"retained accounting used another allocation");
        if(disk)check(disk->stats().read_bytes==reads,"eligibility/accounting promoted cold KV");
        auto fork=fork_kvmem_checkpoint_payload(branch);std::uint8_t changed=91;
        fork[0].write(0,&changed,1);
        std::uint8_t original=0,updated=0;record.read(0,&original,1);fork[0].read(0,&updated,1);
        check(original==17 && updated==91,"branch write mutated the checkpoint's native bytes");
        auto legacy=cp;legacy.canonical_source.reset();legacy.kv_snapshot=capture_kvmem_snapshot(source->records,1,false,storage);
        check(kvmem_checkpoint_payload_covers(legacy,1,16),"legacy sealed manifest was rejected");
        check(!same_kvmem_checkpoint_payload(legacy,cp),"different immutable owner types were equated by position");
        source->valid_tokens[0]=63;
        check(!kvmem_checkpoint_payload_covers(cp,1,16),"incomplete exact Mean-K coverage was accepted");
    }
    check(account->charged_bytes()==0,"canonical metadata lease leaked");
    check(storage.charged_bytes()==0 && (!disk || disk->charged_bytes()==0),"immutable payload owner leaked");
}
}
int main() {
    try {canonical_owner(false);canonical_owner(true);std::cout<<"PASS immutable canonical and legacy owners; fork isolation, provenance, exact index and cold accounting\n";}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
  return 0;
}
