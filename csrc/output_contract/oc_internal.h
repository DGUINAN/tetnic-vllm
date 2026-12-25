// Internal (non-ABI) definitions for the Output Contract context + records.
#ifndef OC_INTERNAL_H
#define OC_INTERNAL_H
#include "output_contract.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <cstdint>
#include <new>

struct OutputRecord {
    std::vector<int32_t> token_ids;
    std::vector<int32_t> logprob_ids;
    std::vector<uint8_t> reasoning;
    std::vector<int64_t> kv_gpu_gids;
    std::vector<int64_t> kv_host_gids;
    std::vector<uint8_t> kv_hashes_join;
    int64_t hlen = 0;
    std::vector<uint8_t> model_class;
};

struct OcContext {
    std::unordered_map<int64_t, OutputRecord> records;  // handle -> record
    std::unordered_map<std::string, int64_t>  by_req;    // req_id -> handle
    int64_t next_handle = 1;

    // S4 dispatch queues (drained by the vogon's networking layer).
    std::vector<std::vector<uint8_t>> signed_queue;                       // canonical signed bytes
    std::unordered_map<std::string, std::vector<std::vector<uint8_t>>> kv_queues;  // peer_id -> envelopes
};

#endif /* OC_INTERNAL_H */
