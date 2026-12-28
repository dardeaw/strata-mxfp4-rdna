// ncx_mux.inc - `ncx serve --parallel N`: several requests at once (mixed batch) with fair admission. Included by ncx_main.cu after ncx_serve.inc.
//
// Protocol: the one of ncx_serve.inc with a request id. GEN takes the key rid=<n>; every line that belongs to a request starts with "@<n> " (RESUME / PP / T / DONE / ERR as before);
// STOP <n> ends one request, STOP all of them. INFO says mux=<N>. The host sends every request at once, the engine queues and schedules them.
//
// One request alone runs exactly the code of the plain serve loop: full prefill chunks, speculative decode, the resident K/V and every expert slot. A second request gets a slot when it
// arrives: ~30 MiB of recurrent state (allocated once, from the free VRAM) and a K/V block borrowed from the coldest expert slots, given back when the request ends.
//   decode    all decoding requests advance one token per step in ONE forward (Engine::mux)
//   prefill   the request with the least prefill time so far goes next, in chunks of at most NCX_MUX_CHUNK rows while anybody else is active
//   both      after a prefill chunk the decoding requests get NCX_MUX_SHARE times its duration
// A conversation that leaves a mux slot is kept in host RAM (NCX_MUX_PARK_MIB, default 1024), so its next turn still reuses the prefix.

static constexpr int MUX_MAX = 8;  // rows of the logits buffer and of a decode-sized step

// kv_res_cap > 0 is the resident/no-resident split: a plain (or uncapped elastic) KV has none, so mux is
// honestly unavailable there. With an elastic cap (NCX_ELASTIC_KV_MAX_GIB) the cap becomes kv_res_cap:
// slot 0's KV is the elastic resident allocation and the other slots borrow expert-pool blocks as always.
static bool mux_supported(const Engine& e) { return !e.tier.full && !e.peer && e.kv_res_cap > 0 && e.tier.nhot >= 8 && e.stc; }

struct MuxConv {                 // a conversation: the tokens whose K/V is held, and the recurrent state at some of its positions
    std::vector<int> live;
    std::vector<NcxCkpt> cks;
    std::vector<uint8_t> kv;     // host copy of the cells [0, live.size()) (parked conversations only)
    uint64_t used = 0;
    int id = 0;                  // for the owner of the MTP cells
};

struct MuxSlot {                 // what a sequence needs on the GPU; slot 0 is the resident one
    bool ready = false;
    std::vector<Engine::SeqG> g;
    NcRollbackDesc* d_rb = nullptr;
    NcRollbackDesc* d_spec_rb = nullptr;
    bool spec_hist_ready = false, spec_hist_failed = false;
    std::array<double, 8> joint_chain{0.7, 0.5, 0.35, 0.25, 0.17, 0.12, 0.08, 0.05};
    int joint_probe_every = 4, joint_skip_streak = 0;
    static constexpr int kMuxMtpCap = 4096;
    Engine::SeqD mtp_d;
    bf16* mtp_h_prev = nullptr;
    int mtp_pos = 0;
    bool mtp_h_ready = false, mtp_alloc_done = false, mtp_alloc_failed = false;
    // position and K/V place while another slot is active
    int pos = 0, cap = 0;
    size_t blk = Engine::NO_BLK;
    bool spilled = false;
    std::vector<Engine::SeqD> d;
    MuxConv conv;
    int req = -1;                // running request, -1 idle
};

struct MuxReq {
    enum Phase { ENCODE, WAIT, PREFILL, DECODE } ph = WAIT;
    long rid = 0;
    int slot = -1;
    std::vector<int> ids;
    std::vector<int> key;        // ids for the prefix cache: a picture's placeholders are replaced by numbers of its content (>= VOCAB)
    std::vector<uint64_t> img_id;
    int max_new = 0, top_k = 0;
    float temp = 0.f, top_p = 1.f, min_p = 0.005f;
    std::vector<int> pred;
    std::mt19937_64 rng;
    std::vector<std::string> images;
    std::future<std::string> enc;  // picture encoding ("" = fine)
    std::vector<uint16_t> img;
    std::vector<size_t> img_counts;
    size_t img_next = 0;
    bool resumed = false;        // parked in the middle of its decode: goes on where it was
    int reused = 0, o = 0;
    bool mtp = false, have_prev = false;
    double t_arr = 0, t0 = 0, tg0 = 0, pp_ms = 0, served = 0, last_line = 0;
    int next = -1, gen = 0;
    uint64_t hits = 0, looks = 0;
    std::unique_ptr<Spec2> spec;
};

// as ncx_sample; without a top-p cut only tokens above min_p * p(best) can be drawn, so nothing else is sorted
static int mux_sample(const float* lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    if (top_p < 1.0f || min_p <= 0.f || top_k > 0) return ncx_sample(std::vector<float>(lg, lg + VOCAB), temp, top_p, min_p, top_k, rng);
    float mx = lg[0];
    for (int i = 1; i < VOCAB; ++i) mx = lg[i] > mx ? lg[i] : mx;
    const float cut = mx + temp * std::log(min_p);
    std::vector<std::pair<float, int>> c;
    for (int i = 0; i < VOCAB; ++i) if (lg[i] >= cut) c.emplace_back(lg[i], i);
    std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    if (c.empty()) return 0;
    if (c.size() > 512) c.resize(512);
    double tot = 0;
    std::vector<double> p(c.size());
    for (size_t i = 0; i < c.size(); ++i) { p[i] = std::exp(((double)c[i].first - mx) / temp); tot += p[i]; }
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), a = 0;
    for (size_t i = 0; i < c.size(); ++i) { a += p[i]; if (r <= a) return c[i].second; }
    return c[0].second;
}

struct Mux {
    Engine& e;
    const int tmax, N, max_ck;
    const bool prefix_cache;
    NcxVision* vis;
    std::vector<MuxSlot> S;
    std::map<int, MuxReq> R;     // by arrival number
    std::vector<MuxConv> parked;
    int seq = 0, conv_seq = 0, act = 0, mtp_conv = -1, mtp_pos = 0;
    uint64_t clock = 0;
    const bool mtp_loaded, cpu_base;
    std::unique_ptr<Spec2> proto;
    std::string out;
    struct Pic { std::vector<uint16_t> emb; size_t n = 0; uint64_t used = 0; };
    std::map<uint64_t, Pic> pics;  // encoded pictures by content (a chat sends all of its pictures again every turn)
    size_t cell = 0, park_max = 0;
    int chunk_max = 4096;
    double share = 0.5, solo_since = 0;
    std::vector<float> rows;

    Mux(Engine& en, int tm, int n, int ck, bool pc, NcxVision* v)
        : e(en), tmax(tm), N(n), max_ck(ck), prefix_cache(pc), vis(v), S((size_t)n), mtp_loaded(en.mtp.loaded), cpu_base(en.cpu_experts_on) {
        if (const char* x = std::getenv("NCX_MUX_CHUNK")) chunk_max = std::max(tmax, std::atoi(x));
        if (const char* x = std::getenv("NCX_MUX_SHARE")) share = std::max(0.0, std::atof(x));
        park_max = (size_t)(std::getenv("NCX_MUX_PARK_MIB") ? std::max(0, std::atoi(std::getenv("NCX_MUX_PARK_MIB"))) : 1024) << 20;
        MuxSlot& h = S[0];
        h.ready = true;
        h.d_rb = e.mtp.d_rb;
        h.g.resize(e.L.size());
        h.d.resize(e.L.size());
        for (size_t i = 0; i < e.L.size(); ++i) {
            const Layer& l = e.L[i];
            if (l.mixer == 1) h.g[i] = {l.gdp.q_conv, l.gdp.k_conv, l.gdp.v_conv, l.gdp.ssm};
            if (l.mixer == 2) { h.d[i] = {l.dsa.kc, l.dsa.vc, l.dsa.ikc}; cell += (size_t)(2 * ATT_HD + IDX_HD) * 2; }
        }
        h.conv.id = ++conv_seq;
        rows.resize((size_t)N * VOCAB);
        proto.reset(new Spec2(e));
    }

    // ---- output -----------------------------------------------------------------------------------------------
    void line(const MuxReq& r, const char* fmt, ...) {
        char b[512];
        int n = std::snprintf(b, sizeof b, "@%ld ", r.rid);
        va_list ap;
        va_start(ap, fmt);
        n += std::vsnprintf(b + n, sizeof b - (size_t)n - 1, fmt, ap);
        va_end(ap);
        out.append(b, (size_t)std::min(n, (int)sizeof b - 2));
        out.push_back('\n');
    }
    void flush() { if (!out.empty()) { std::fwrite(out.data(), 1, out.size(), stdout); std::fflush(stdout); out.clear(); } }

    // ---- slots ------------------------------------------------------------------------------------------------
    bool ensure_mtp_slot(int i) {
        MuxSlot& s = S[(size_t)i];
        if (s.mtp_alloc_done) return !s.mtp_alloc_failed;
        if (!e.mtp.loaded) { s.mtp_alloc_failed = true; s.mtp_alloc_done = true; return false; }
        const size_t kc_b = (size_t)MuxSlot::kMuxMtpCap * ATT_HD * 2;
        const size_t ik_b = (size_t)MuxSlot::kMuxMtpCap * IDX_HD * 2;
        const size_t hp_b = (size_t)H * 2;
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, kc_b * 2 + ik_b + hp_b + 1024) != cudaSuccess) {
            (void)cudaGetLastError();
            s.mtp_alloc_failed = true;
            s.mtp_alloc_done = true;
            return false;
        }
        auto take = [&](size_t b) { uint8_t* q = p; p += (b + 255) & ~(size_t)255; return q; };
        s.mtp_d.kc = (bf16*)take(kc_b);
        s.mtp_d.vc = (bf16*)take(kc_b);
        s.mtp_d.ikc = (bf16*)take(ik_b);
        s.mtp_h_prev = (bf16*)take(hp_b);
        s.mtp_pos = 0;
        s.mtp_h_ready = false;
        s.mtp_alloc_done = true;
        return true;
    }

    bool ensure_spec_hist(int i) {
        MuxSlot& s = S[(size_t)i];
        if (s.spec_hist_ready) return true;
        if (s.spec_hist_failed) return false;
        if (i == 0) {
            if (!e.mtp.d_rb) { s.spec_hist_failed = true; return false; }
            for (size_t k = 0; k < e.L.size(); ++k) {
                if (e.L[k].mixer != 1) continue;
                const Gdp& l = e.L[k].gdp;
                if (!l.ssm_hist) { s.spec_hist_failed = true; return false; }
                s.g[k].q_hist = l.q_hist;
                s.g[k].k_hist = l.k_hist;
                s.g[k].v_hist = l.v_hist;
                s.g[k].ssm_hist = l.ssm_hist;
            }
            s.d_spec_rb = e.mtp.d_rb;
            s.spec_hist_ready = true;
            return true;
        }
        size_t per_conv = (size_t)HIST_SLOTS * (DQ + DK + DV) * 3 * 2 + 1024;
        size_t per_ssm = (size_t)HIST_SLOTS * GDP_HEADS * GDP_V * GDP_QK * 4 + 256;
        size_t n = 0;
        for (auto& l : e.L) n += l.mixer == 1;
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, (per_conv + per_ssm) * n + 256) != cudaSuccess) {
            (void)cudaGetLastError();
            s.spec_hist_failed = true;
            return false;
        }
        std::vector<NcRollbackDesc> desc;
        auto take = [&](size_t b) { uint8_t* q = p; p += (b + 255) & ~(size_t)255; return q; };
        for (size_t k = 0; k < e.L.size(); ++k) {
            if (e.L[k].mixer != 1) continue;
            Engine::SeqG& g = s.g[k];
            g.q_hist = (bf16*)take((size_t)HIST_SLOTS * DQ * 3 * 2);
            g.k_hist = (bf16*)take((size_t)HIST_SLOTS * DK * 3 * 2);
            g.v_hist = (bf16*)take((size_t)HIST_SLOTS * DV * 3 * 2);
            g.ssm_hist = (float*)take((size_t)HIST_SLOTS * GDP_HEADS * GDP_V * GDP_QK * 4);
            desc.push_back({g.q, g.q_hist, (unsigned long long)DQ * 3 * 2});
            desc.push_back({g.k, g.k_hist, (unsigned long long)DK * 3 * 2});
            desc.push_back({g.v, g.v_hist, (unsigned long long)DV * 3 * 2});
            desc.push_back({g.ssm, g.ssm_hist, (unsigned long long)GDP_HEADS * GDP_V * GDP_QK * 4});
        }
        if (cudaMalloc(&s.d_spec_rb, desc.size() * sizeof(NcRollbackDesc)) != cudaSuccess) {
            (void)cudaGetLastError();
            s.spec_hist_failed = true;
            return false;
        }
        CK(cudaMemcpy(s.d_spec_rb, desc.data(), desc.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice));
        s.spec_hist_ready = true;
        return true;
    }


    int running() const { int n = 0; for (auto& s : S) n += s.req >= 0; return n; }
    bool slot_ready(int i) {
        MuxSlot& s = S[(size_t)i];
        if (s.ready) return true;
        size_t per = (size_t)(DQ + DK + DV) * 6 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4 + 1024, n = 0;
        for (auto& l : e.L) n += l.mixer == 1;
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, per * n + 256) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        s.g.resize(e.L.size());
        s.d.resize(e.L.size());
        std::vector<NcRollbackDesc> desc;
        auto take = [&](size_t b) { uint8_t* q = p; p += (b + 255) & ~(size_t)255; return q; };
        for (size_t k = 0; k < e.L.size(); ++k) {
            if (e.L[k].mixer != 1) continue;
            Engine::SeqG& g = s.g[k];
            const Gdp& l = e.L[k].gdp;
            g.q = (bf16*)take((size_t)DQ * 6);
            g.k = (bf16*)take((size_t)DK * 6);
            g.v = (bf16*)take((size_t)DV * 6);
            g.ssm = (float*)take((size_t)GDP_HEADS * GDP_V * GDP_QK * 4);
            desc.push_back({g.q, l.q_hist, (unsigned long long)DQ * 6});
            desc.push_back({g.k, l.k_hist, (unsigned long long)DK * 6});
            desc.push_back({g.v, l.v_hist, (unsigned long long)DV * 6});
            desc.push_back({g.ssm, l.ssm_hist, (unsigned long long)GDP_HEADS * GDP_V * GDP_QK * 4});
        }
        if (e.mtp.d_rb) {
            if (cudaMalloc(&s.d_rb, desc.size() * sizeof(NcRollbackDesc)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            CK(cudaMemcpy(s.d_rb, desc.data(), desc.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice));
        }
        s.ready = true;
        std::fprintf(stderr, "[mux] slot %d: %.1f MiB of recurrent state\n", i, per * n / 1048576.0);
        return true;
    }
    // the engine's own members describe slot `i` from here on (its work is queued on the same stream: nothing to wait for)
    void stash() {
        MuxSlot& s = S[(size_t)act];
        s.pos = e.pos;
        s.cap = e.kv_cap_now;
        s.blk = e.kv_blk;
        for (size_t k = 0; k < e.L.size(); ++k)
            if (e.L[k].mixer == 2) { s.d[k] = {e.L[k].dsa.kc, e.L[k].dsa.vc, e.L[k].dsa.ikc}; s.spilled = e.L[k].dsa.kv_spilled; }
        if (e.mtp.loaded) mtp_pos = e.mtp.mpos;
    }
    void activate(int i) {
        stash();
        act = i;
        MuxSlot& s = S[(size_t)i];
        for (size_t k = 0; k < e.L.size(); ++k) {
            Layer& l = e.L[k];
            if (l.mixer == 1) { l.gdp.q_conv = s.g[k].q; l.gdp.k_conv = s.g[k].k; l.gdp.v_conv = s.g[k].v; l.gdp.ssm = s.g[k].ssm; }
            if (l.mixer == 2) { l.dsa.kc = s.d[k].kc; l.dsa.vc = s.d[k].vc; l.dsa.ikc = s.d[k].ikc; l.dsa.kv_spilled = s.spilled; }
        }
        e.pos = s.pos;
        if (i == 0) e.kv_trim_to(s.pos);  // slot 0's elastic chunks above its live length are dead (when enabled)
        e.kv_cap_now = s.cap;
        e.kv_blk = s.blk;
        e.kv_home = i == 0;
        e.mtp.d_rb = s.d_rb;
        // the MTP cells belong to one conversation; for every other one the drafter does not exist
        e.mtp.loaded = mtp_loaded && s.conv.id == mtp_conv;
        if (e.mtp.loaded) e.mtp.mpos = mtp_pos;
        MuxReq* r = s.req >= 0 ? &R.at(s.req) : nullptr;
        e.kv_want = r ? (int)r->ids.size() : 0;
        multi();
    }
    void multi() {
        bool other = act != 0;
        for (int k = 0; k < N; ++k) other |= k != act && (S[(size_t)k].req >= 0 || S[(size_t)k].blk != Engine::NO_BLK);
        e.kv_multi = other;
    }
    // the K/V block of the active mux slot goes back to the expert cache
    void drop_kv() {
        if (e.pp_on) e.pp_end();
        CK(cudaStreamSynchronize(e.st));
        CK(cudaStreamSynchronize(e.stc));
        if (e.kv_blk != Engine::NO_BLK) e.blk_drop(e.kv_blk);
        e.kv_blk = Engine::NO_BLK;
        e.pos = 0;
        if (act == 0) e.kv_point(nullptr, e.kv_res_cap); else e.kv_cap_now = 0;
        e.blk_restore();
    }

    // ---- conversations ----------------------------------------------------------------------------------------
    static void prune(MuxConv& c) {
        for (size_t i = 0; i < c.cks.size();)
            if (ncx_lcp(c.cks[i].toks, c.live, c.cks[i].toks.size()) < c.cks[i].toks.size()) c.cks.erase(c.cks.begin() + (long)i); else ++i;
    }
    int best_ck(const MuxConv& c, const std::vector<int>& ids) const {
        int b = -1;
        if (!prefix_cache) return b;
        for (size_t i = 0; i < c.cks.size(); ++i) {
            const size_t n = c.cks[i].toks.size();
            if (n >= ids.size() || n > c.live.size() || ncx_lcp(c.cks[i].toks, ids, n) < n) continue;
            if (b < 0 || n > c.cks[(size_t)b].toks.size()) b = (int)i;
        }
        return b;
    }
    // recurrent state of the active slot at e.pos (force: even where the prefix cache would not keep one)
    void add_ckpt(bool force = false) {
        MuxConv& c = S[(size_t)act].conv;
        if (!force && (!prefix_cache || e.pos < 16)) return;
        if (c.live.size() < (size_t)e.pos) return;
        for (auto& k : c.cks) if (k.toks.size() == (size_t)e.pos && ncx_lcp(k.toks, c.live, k.toks.size()) == k.toks.size()) { k.used = ++clock; return; }
        const int lim = act == 0 ? max_ck : std::min(max_ck, 3);
        while ((int)c.cks.size() >= lim) {
            size_t v = 0;
            for (size_t i = 1; i < c.cks.size(); ++i) if (c.cks[i].used < c.cks[v].used) v = i;
            c.cks.erase(c.cks.begin() + (long)v);
        }
        NcxCkpt k;
        k.toks.assign(c.live.begin(), c.live.begin() + e.pos);
        ncx_ckpt_save(e, k);
        k.used = ++clock;
        c.cks.push_back(std::move(k));
    }
    void kv_host(std::vector<uint8_t>& b, size_t n, bool save) {
        size_t off = 0;
        if (save) b.resize(n * cell);
        for (auto& l : e.L) {
            if (l.mixer != 2) continue;
            const std::pair<bf16*, int> t[3] = {{l.dsa.kc, ATT_HD}, {l.dsa.vc, ATT_HD}, {l.dsa.ikc, IDX_HD}};
            for (auto& x : t) {
                const size_t by = n * (size_t)x.second * 2;
                if (save) CK(cudaMemcpyAsync(b.data() + off, x.first, by, cudaMemcpyDeviceToHost, e.st));
                else CK(cudaMemcpyAsync(x.first, b.data() + off, by, cudaMemcpyHostToDevice, e.st));
                off += by;
            }
        }
        CK(cudaStreamSynchronize(e.st));
    }
    size_t conv_bytes(const MuxConv& c) const {
        size_t b = c.kv.size();
        for (auto& k : c.cks) b += k.blob.size();
        return b;
    }
    // copy of the active slot's conversation in host RAM; the slot is empty afterwards. keep: a running request goes on from it, so it is kept whatever its size
    MuxConv take_conv(bool keep) {
        MuxSlot& s = S[(size_t)act];
        MuxConv c = std::move(s.conv);
        s.conv = MuxConv();
        s.conv.id = ++conv_seq;
        if (c.cks.size() > 3 && act == 0) {  // the newest ones: the end of the prompt and of the reply
            std::sort(c.cks.begin(), c.cks.end(), [](const NcxCkpt& a, const NcxCkpt& b) { return a.toks.size() > b.toks.size(); });
            c.cks.resize(3);
        }
        size_t n = 0;
        for (auto& k : c.cks) n = std::max(n, k.toks.size());
        if (n < c.live.size()) c.live.resize(n);
        size_t need = n * cell;
        for (auto& k : c.cks) need += k.blob.size();
        if (!keep && (c.live.size() < 256 || need > park_max)) { c.live.clear(); c.cks.clear(); }
        if (!c.live.empty()) kv_host(c.kv, c.live.size(), true);
        c.used = ++clock;
        return c;
    }
    void park(MuxConv&& c) {
        if (c.live.empty()) return;
        size_t tot = conv_bytes(c);
        for (auto& p : parked) tot += conv_bytes(p);
        while (tot > park_max) {
            size_t v = parked.size();  // (id < 0: a running request goes on from it)
            for (size_t i = 0; i < parked.size(); ++i) if (parked[i].id >= 0 && (v == parked.size() || parked[i].used < parked[v].used)) v = i;
            if (v == parked.size()) break;
            tot -= conv_bytes(parked[v]);
            parked.erase(parked.begin() + (long)v);
        }
        parked.push_back(std::move(c));
    }
    // a parked conversation in the active (empty) slot; false: no room for its K/V
    bool unpark(MuxConv& c, int want) {
        e.pos = 0;
        e.kv_want = want;
        if (!e.kv_fit((int)c.live.size() + 1)) return false;
        if (act == 0 && (int)c.live.size() > std::max(e.kv_cap_now, e.kv_res_cap)) {
            for (auto& l : e.L) if (l.mixer == 2) { l.dsa.kv_spilled = true; l.dsa.kc = l.dsa.kc_hdev; l.dsa.vc = l.dsa.vc_hdev; l.dsa.ikc = l.dsa.ikc_hdev; }
            e.kv_host_spilled = true;
        }
        if (act == 0 && !e.kv_host_spilled) e.kv_ensure((int)c.live.size() + 1);  // remap elastic chunks the copy-in lands on (no-op for borrowed/host)
        kv_host(c.kv, c.live.size(), false);
        c.kv = std::vector<uint8_t>();
        S[(size_t)act].conv = std::move(c);
        return true;
    }
    void mtp_take(MuxConv& c) {
        if (mtp_conv == c.id) return;
        mtp_conv = c.id;
        auto clear = [&](MuxConv& o) { for (auto& k : o.cks) k.mtp_ok = false; };
        for (auto& s : S) clear(s.conv);
        for (auto& p : parked) clear(p);
    }

    // ---- requests ---------------------------------------------------------------------------------------------
    void parse(const std::string& ln) {
        MuxReq r;
        std::istringstream iss(ln.substr(4));
        std::string tok, csv, predcsv;
        uint64_t seed = 42;
        bool prefill_only = false;
        iss >> tok;
        r.max_new = std::max(0, std::atoi(tok.c_str()));
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "rid") r.rid = std::atol(v.c_str());
            else if (k == "temperature" || k == "temp") r.temp = (float)std::atof(v.c_str());
            else if (k == "top_p") r.top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") r.min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") r.top_k = std::atoi(v.c_str());
            else if (k == "seed") seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") r.images.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;
        }
        if (prefill_only) r.max_new = 0;
        auto ints = [](const std::string& s, std::vector<int>& o) {
            const char* p = s.c_str();
            char* q = nullptr;
            while (*p) {
                const long v = std::strtol(p, &q, 10);
                if (q == p || v < 0 || v >= VOCAB) { o.clear(); return false; }
                o.push_back((int)v);
                p = q;
                if (*p == ',') ++p;
            }
            return true;
        };
        const bool ok = ints(csv, r.ids);
        ints(predcsv, r.pred);
        if (!ok || r.ids.empty()) { line(r, ok ? "ERR empty_prompt" : "ERR bad_token"); return; }
        if ((int)r.ids.size() >= e.max_ctx) { line(r, "ERR prompt_exceeds_ctx"); return; }
        if (!r.images.empty() && !vis) { line(r, "ERR images_not_enabled (start with --vision PACK)"); return; }
        r.rng.seed(seed);
        r.t_arr = r.last_line = now_s();
        r.key = r.ids;
        if (!r.images.empty()) r.ph = MuxReq::ENCODE;
        R.emplace(++seq, std::move(r));
    }
    // pictures: one request at a time; on the CPU beside the running steps, on the GPU in between
    void encode_step() {
        for (auto& kv : R) {
            MuxReq& r = kv.second;
            if (r.ph != MuxReq::ENCODE) continue;
            if (!r.enc.valid()) {
                MuxReq* q = &r;  // (std::map: the address stays)
                NcxVision* v = vis;
                const std::map<uint64_t, Pic>* have = &pics;  // (changed only when no encoding runs)
                r.enc = std::async(vis->on_gpu() ? std::launch::deferred : std::launch::async, [q, v, have]() -> std::string {
                    for (auto& pth : q->images) {
                        uint64_t id = 1469598103934665603ull;
                        std::ifstream f(pth, std::ios::binary);
                        for (std::istreambuf_iterator<char> it(f), end; it != end; ++it) id = (id ^ (uint8_t)*it) * 1099511628211ull;
                        q->img_id.push_back(id);
                        const auto hit = have->find(id);
                        if (hit != have->end()) {
                            q->img_counts.push_back(hit->second.n);
                            q->img.insert(q->img.end(), hit->second.emb.begin(), hit->second.emb.end());
                            continue;
                        }
                        std::vector<float> chw;
                        int ih = 0, iw = 0, gh = 0, gw = 0;
                        std::string err;
                        std::vector<uint16_t> emb;
                        if (!ncx_load_image_rgb(pth, 0, 0, chw, &ih, &iw) || !v->encode(chw.data(), ih, iw, emb, gh, gw, err)) return "image_failed " + err;
                        q->img_counts.push_back((size_t)gh * (size_t)gw);
                        q->img.insert(q->img.end(), emb.begin(), emb.end());
                    }
                    return "";
                });
            }
            if (!vis->on_gpu() && r.enc.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
            std::string err = r.enc.get();
            size_t total = 0, n10 = 0;
            for (size_t c : r.img_counts) total += c;
            for (int t : r.ids) n10 += t == 10;
            if (err.empty() && n10 == r.img_counts.size() && n10 != total) {
                std::vector<int> x;
                x.reserve(r.ids.size() + total);
                size_t k = 0;
                for (int t : r.ids) if (t == 10 && k < r.img_counts.size()) x.insert(x.end(), r.img_counts[k++], 10); else x.push_back(t);
                r.ids.swap(x);
                n10 = total;
            }
            if (err.empty() && n10 != total) err = "image_token_count " + std::to_string(n10) + " placeholders vs " + std::to_string(total) + " image tokens";
            if (err.empty() && (int)r.ids.size() >= e.max_ctx) err = "prompt_exceeds_ctx";
            if (!err.empty()) { line(r, "ERR %s", err.c_str()); R.erase(kv.first); return; }
            r.key = r.ids;
            size_t at = 0, off = 0;
            for (size_t k = 0; k < r.img_counts.size(); ++k) {
                uint64_t h = r.img_id[k];
                for (size_t n = 0; n < r.img_counts[k]; ++at)
                    if (r.key[at] == 10) { h = NgramLast::mix(h + n++); r.key[at] = VOCAB + (int)(h % (uint64_t)(0x7fffffff - VOCAB)); }
                Pic& p = pics[r.img_id[k]];
                const size_t sz = r.img_counts[k] * (size_t)H;
                if (p.n == 0) { p.n = r.img_counts[k]; p.emb.assign(r.img.begin() + (long)off, r.img.begin() + (long)(off + sz)); }
                p.used = ++clock;
                off += sz;
            }
            for (size_t tot = 0;;) {  // at most 128 MiB of them
                tot = 0;
                auto v = pics.begin();
                for (auto i = pics.begin(); i != pics.end(); ++i) { tot += i->second.emb.size() * 2; if (i->second.used < v->second.used) v = i; }
                if (tot <= (size_t)128 << 20 || pics.size() < 2) break;
                pics.erase(v);
            }
            r.ph = MuxReq::WAIT;
            return;
        }
    }
    void done(int id, const char* finish) {
        MuxReq& r = R.at(id);
        const double tg = r.tg0 > 0 ? (now_s() - r.tg0) * 1000.0 : 0.0;
        unsigned long long pd = 0, pa = 0;
        if (r.spec) {
            pd = r.spec->st.drafted[0];
            pa = r.spec->st.accepted[0];
            proto.reset(new Spec2(*r.spec));  // costs and acceptance estimates carry over
        }
        line(r, "DONE %d %d %.2f %.2f %s 0 0 %d %llu %llu %llu %llu", r.gen, (int)r.ids.size(), r.pp_ms, tg, finish, r.reused, (unsigned long long)r.hits, (unsigned long long)r.looks, pd, pa);
        flush();
        if (r.slot >= 0) {
            activate(r.slot);
            MuxSlot& s = S[(size_t)r.slot];
            {
                s.conv.live.resize(std::min(s.conv.live.size(), (size_t)e.pos));
                prune(s.conv);
                if (r.ph == MuxReq::DECODE) add_ckpt();
            }
            s.req = -1;
            if (r.slot != 0) {
                park(take_conv(false));
                drop_kv();
            }
        }
        R.erase(id);
        solo_since = now_s();
        multi();
    }
    // the running request of the active slot leaves the GPU and waits for room (its K/V could not grow)
    void preempt(int id) {
        MuxReq& r = R.at(id);
        add_ckpt(true);
        MuxConv c = take_conv(true);
        c.id = -id;  // found again by its request
        parked.push_back(std::move(c));
        drop_kv();
        S[(size_t)act].req = -1;
        r.slot = -1;
        r.mtp = false;
        r.resumed = true;
        r.ph = MuxReq::WAIT;
        std::fprintf(stderr, "[mux] request %ld waits for K/V room at %d tokens\n", r.rid, (int)parked.back().live.size());
    }
    // K/V room for `n` more cells of the active slot
    bool room(int id, int n) {
        if (act == 0 && !e.kv_multi) return true;  // alone: forward() / pp_begin() grow or spill as ever
        if (e.pos + n <= e.kv_cap_now) return true;
        if (e.kv_fit(e.pos + n)) return true;
        preempt(id);
        return false;
    }
    bool admit(int id) {
        MuxReq& r = R.at(id);
        const int nrun = running();
        stash();
        for (auto& s : S) if (s.req >= 0 && s.spilled) return false;  // its cells live in the bounce buffers: it runs alone
        int slot = -1;
        for (int i = 0; i < N && slot < 0; ++i) if (S[(size_t)i].req < 0 && slot_ready(i)) slot = i;
        if (slot < 0) return false;
        // the longest prefix that is held
        const bool img = !r.images.empty();
        int pk = -1, ck = -1;
        size_t len = 0;
        if (r.resumed) {
            for (size_t i = 0; i < parked.size(); ++i) if (parked[i].id == -id) pk = (int)i;
        } else {
            if (S[0].req < 0 && (ck = best_ck(S[0].conv, r.key)) >= 0) len = S[0].conv.cks[(size_t)ck].toks.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].id < 0) continue;
                const int k = best_ck(parked[i], r.key);
                if (k >= 0 && parked[i].cks[(size_t)k].toks.size() > len) { pk = (int)i; ck = k; len = parked[i].cks[(size_t)k].toks.size(); }
            }
        }
        if (std::getenv("NCX_MUX_LOG")) {
            std::fprintf(stderr, "[mux] admit rid %ld n %zu slot %d pk %d ck %d len %zu | slot0 live %zu cks", r.rid, r.ids.size(), slot, pk, ck, len, S[0].conv.live.size());
            for (auto& k : S[0].conv.cks) std::fprintf(stderr, " %zu", k.toks.size());
            for (auto& c : parked) { std::fprintf(stderr, " | parked live %zu lcp %zu MiB %zu cks", c.live.size(), ncx_lcp(c.live, r.ids, std::min(c.live.size(), r.ids.size())), conv_bytes(c) >> 20); for (auto& k : c.cks) std::fprintf(stderr, " %zu", k.toks.size()); }
            std::fprintf(stderr, "\n");
        }
        activate(slot);
        const bool in_place = pk < 0 && ck >= 0;  // only ever slot 0
        if (slot == 0 && !in_place && !S[0].conv.live.empty()) {
            if (nrun > 0 || pk >= 0) park(take_conv(false));  // others are active: this conversation will be back
            const bool had = pk >= 0;
            pk = -1;  // (the list changed)
            if (had) for (size_t i = 0; i < parked.size(); ++i) if (r.resumed ? parked[i].id == -id : best_ck(parked[i], r.key) >= 0 && parked[i].cks[(size_t)best_ck(parked[i], r.key)].toks.size() == len) pk = (int)i;
        }
        const int want = (int)r.ids.size();
        MuxSlot& s = S[(size_t)slot];
        if (pk >= 0 && pk < (int)parked.size()) {
            MuxConv c = std::move(parked[(size_t)pk]);
            parked.erase(parked.begin() + pk);
            const std::vector<int> t = r.resumed ? c.live : r.ids;
            if (!unpark(c, std::max(want, (int)t.size()))) { parked.push_back(std::move(c)); if (slot) drop_kv(); return false; }
            if (r.resumed) {
                s.conv.id = ++conv_seq;
                ck = -1;
                for (size_t i = 0; i < s.conv.cks.size(); ++i) if (s.conv.cks[i].toks.size() == s.conv.live.size()) ck = (int)i;
                if (ck < 0) { e.reset(); r.o = 0; }  // it had not read anything yet
            } else ck = best_ck(s.conv, r.key);
        } else if (!in_place) {
            s.conv = MuxConv();
            s.conv.id = ++conv_seq;
            ck = -1;
            e.reset();
            e.kv_want = want;
            if (e.kv_multi && !e.kv_fit(want + 1)) { if (slot) drop_kv(); return false; }
        }
        s.req = id;
        s.mtp_pos = 0;
        s.mtp_h_ready = false;
        r.slot = slot;
        // the drafter: free when no running request holds its cells
        bool mtp_free = mtp_loaded && g_serve_spec && !img && !r.resumed;
        for (auto& o : S) if (o.req >= 0 && &o != &s && o.conv.id == mtp_conv && R.at(o.req).mtp) mtp_free = false;
        if (mtp_free) mtp_take(s.conv);
        e.mtp.loaded = mtp_loaded && s.conv.id == mtp_conv;
        r.mtp = mtp_free;
        e.kv_want = want;
        multi();
        const double t = now_s();
        if (!r.resumed) r.t0 = t;
        if (ck >= 0) {
            NcxCkpt& k = s.conv.cks[(size_t)ck];
            if (!k.mtp_ok) r.mtp = false;
            r.have_prev = true;
            k.used = ++clock;
            if (e.kv_multi && !e.kv_fit((int)k.toks.size() + 1)) { s.req = -1; r.slot = -1; return false; }
            ncx_ckpt_restore(e, k);
            if (!r.resumed) {
                r.o = r.reused = (int)k.toks.size();
                for (int i = 0; i < r.o; ++i) r.img_next += r.key[(size_t)i] >= VOCAB;
                s.conv.live.resize((size_t)r.reused);
                prune(s.conv);
                line(r, "RESUME %d", r.reused);
            }
        } else if (!r.resumed) {
            e.mtp.mpos = 0;
            r.o = r.reused = 0;
        }
        if (!e.mtp.loaded) r.mtp = false;
        // a newcomer starts level with the least served of the others, so it neither waits for a long prompt nor starves one
        double mn = 1e30;
        for (auto& q : R) if (q.first != id && q.second.ph == MuxReq::PREFILL) mn = std::min(mn, q.second.served);
        r.served = mn < 1e30 ? mn : 0;
        r.ph = r.resumed && r.next >= 0 ? MuxReq::DECODE : MuxReq::PREFILL;
        return true;
    }

    // ---- prefill: one chunk of one request ----------------------------------------------------------------------
    void prefill(int id, const std::function<bool(long)>& stopped) {
        MuxReq& r = R.at(id);
        activate(r.slot);
        MuxSlot& s = S[(size_t)r.slot];
        const double t = now_s();
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
        const int n = (int)r.ids.size();
        const bool alone = R.size() == 1;
        // only the pictures themselves need the small chunks: the text before, between and after them is read like any other
        const bool img = r.key[(size_t)r.o] >= VOCAB;
        int run = r.o + 1;
        if (!r.images.empty()) while (run < n && (r.key[(size_t)run] >= VOCAB) == img) ++run; else run = n;
        // a prompt that ends in an empty [THINK][/THINK] (reasoning off): the history of the next turn has the prompt without it, so its state is kept from before the pair
        const int cut = n > 18 && r.ids[(size_t)n - 2] == 34 && r.ids[(size_t)n - 1] == 35 && r.o < n - 2 ? n - 2 : n;
        const int left = std::min({cut - r.o, alone ? n : chunk_max, run - r.o});
        if (!room(id, left)) return;
        if (img) { e.img_emb.swap(r.img); e.img_count = e.img_emb.size() / H; e.img_next = r.img_next; e.img_active = true; }
        const int ppc = img ? tmax : e.pp_begin(left, tmax);
        int T = std::min(ppc, left);
        const int align = ppc > 4096 ? 32768 : 4096, to4k = align - (r.o % align);
        if (to4k < T) T = to4k;
        if (ppc > tmax && T <= 8 && T < left) T = std::min(left, 9);
        e.forward(r.ids.data() + r.o, T);
        if (r.mtp) {
            Engine::Mtp& mm = e.mtp;
            if (r.have_prev) { int t0i = r.ids[(size_t)r.o]; mtp_kv_only(e, &t0i, mm.h_prev, 1); }
            for (int mo = 1; mo < T; mo += tmax) mtp_kv_only(e, r.ids.data() + r.o + mo, e.d_final_h + (size_t)(mo - 1) * H, std::min(tmax, T - mo));
            CK(cudaMemcpyAsync(mm.h_prev, e.d_final_h + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            r.have_prev = true;
        }
        s.conv.live.insert(s.conv.live.end(), r.key.begin() + r.o, r.key.begin() + r.o + T);
        r.o += T;
        if (img) { r.img_next = e.img_next; e.img_emb.swap(r.img); e.img_active = false; }
        if (r.o == n) e.logits(T - 1, 1);
        else {
            if (r.o % 32768 == 0 || r.o == cut) add_ckpt();
            if (!alone) CK(cudaStreamSynchronize(e.st));  // the scheduler shares out measured time
        }
        r.hits += e.tier.hits - h0;
        r.looks += e.tier.hits - h0 + e.tier.misses - m0;
        double nw = now_s();
        r.served += nw - t;
        if (r.o == n) {
            if (stopped(r.rid)) { r.pp_ms = (nw - r.t0) * 1000.0; done(id, "stopped"); return; }
            // (the first token is picked first: its D2H is the end of the prompt)
            if (r.max_new > 0) r.next = pick(r);
            nw = now_s();
            r.pp_ms = (nw - r.t0) * 1000.0;
            line(r, "PP %d %d %.2f %.2f", r.o, n, r.pp_ms, (r.o - r.reused) / std::max(1e-9, nw - r.t0));
            r.last_line = nw;
            add_ckpt();
            if (r.max_new == 0) { r.ph = MuxReq::PREFILL; done(id, "length"); return; }
            r.ph = MuxReq::DECODE;
            r.tg0 = now_s();
            if (r.temp <= 0.f && g_serve_spec && !e.kv_host_spilled) {  // spec stands down on host-spilled KV
                r.spec.reset(new Spec2(*proto));
                r.spec->cfg.rho0 = e.acfg.spec_rho0;
                r.spec->set_prediction(r.pred);
                r.spec->begin(r.ids, r.next);
            }
            emit(id, r.next);
        } else if (nw - r.last_line > 0.25) {
            line(r, "PP %d %d %.2f %.2f", r.o, n, (nw - r.t0) * 1000.0, (r.o - r.reused) / std::max(1e-9, nw - r.t0));
            r.last_line = nw;
        }
    }
    int pick(MuxReq& r) {
        if (r.temp <= 0.f) return e.argmax_row0();
        CK(cudaMemcpyAsync(rows.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        return mux_sample(rows.data(), r.temp, r.top_p, r.min_p, r.top_k, r.rng);
    }
    // a token goes out; true: the request ended with it (and is gone)
    bool emit(int id, int t) {
        MuxReq& r = R.at(id);
        line(r, "T %d", t);
        ++r.gen;
        r.next = t;
        r.last_line = now_s();
        if (t == 2) { done(id, "stop"); return true; }
        const int pos = r.slot == act ? e.pos : S[(size_t)r.slot].pos;
        if (r.gen >= r.max_new || pos + 1 >= e.max_ctx) { done(id, "length"); return true; }
        return false;
    }

    // ---- decode: one step -------------------------------------------------------------------------------------
    void decode_one(int id) {
        MuxReq& r = R.at(id);
        activate(r.slot);
        if (!room(id, 9)) return;
        MuxConv& c = S[(size_t)r.slot].conv;
        static const bool spec_cpu = std::getenv("NCX_SPEC_CPU") && std::atoi(std::getenv("NCX_SPEC_CPU")) != 0;
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
        std::vector<int> em;
        bool stop = false;
        if (r.spec && e.pos + 2 < e.max_ctx) {
            Spec2& sp = *r.spec;
            sp.cfg.use_mtp = r.mtp && e.acfg.spec_mtp;
            sp.cfg.max_t = std::max(1, std::min(e.acfg.spec_max_t, e.max_ctx - e.pos - 1));
            e.cpu_experts_on = cpu_base && spec_cpu;
            const int y = r.next, n = spec2_cycle(sp, y, r.max_new - r.gen, em, stop);
            e.cpu_experts_on = cpu_base;
            c.live.push_back(y);
            for (int i = 0; i + 1 < n; ++i) c.live.push_back(em[(size_t)i]);
        } else {
            e.forward(&r.next, 1);
            c.live.push_back(r.next);
            e.logits(0, 1);
            em.push_back(pick(r));
        }
        r.hits += e.tier.hits - h0;
        r.looks += e.tier.hits - h0 + e.tier.misses - m0;
        for (int t : em) if (emit(id, t)) return;
    }
    void decode(std::vector<int> ids) {
        if (ids.size() == 1) { decode_one(ids[0]); return; }
        static const bool mux_spec = [] {
            const char* v = std::getenv("NCX_MUX_SPEC");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        static const bool mux_joint = [] {
            const char* v = std::getenv("NCX_MUX_JOINT_PLAN");
            return v == nullptr || (v[0] != '\0' && v[0] != '0');
        }();
        static const bool use_joint_mtp = [] {
            const char* v = std::getenv("NCX_MUX_JOINT_MTP");
            return v == nullptr || (v[0] != '\0' && v[0] != '0');
        }();
        static const int max_mtp_lanes = std::getenv("NCX_JP_MAX_MTP_LANES") ? std::atoi(std::getenv("NCX_JP_MAX_MTP_LANES")) : 4;
        static const double pass_base = std::getenv("NCX_JP_PASS_BASE") ? std::atof(std::getenv("NCX_JP_PASS_BASE")) : 26.0;
        static const double pass_slope = std::getenv("NCX_JP_PASS_SLOPE") ? std::atof(std::getenv("NCX_JP_PASS_SLOPE")) : 3.2;
        static const double draft_base = std::getenv("NCX_JP_DRAFT_BASE") ? std::atof(std::getenv("NCX_JP_DRAFT_BASE")) : 3.5;
        static const double draft_slope = std::getenv("NCX_JP_DRAFT_SLOPE") ? std::atof(std::getenv("NCX_JP_DRAFT_SLOPE")) : 1.0;
        auto pass_ms = [&](int rows) { return pass_base + pass_slope * (double)rows; };
        auto draft_ms = [&](int lanes) { return lanes <= 0 ? 0.0 : draft_base + draft_slope * (double)lanes; };
        auto exp_acc = [](float c) -> double {
            const double cd = c;
            if (cd >= 0.99) return 0.92;
            if (cd >= 0.90) return 0.79;
            return cd < 0.20 ? 0.10 : 0.20 + 0.40 * cd;
        };

        for (size_t i = 0; i < ids.size();) {
            activate(R.at(ids[i]).slot);
            if (room(ids[i], (mux_spec && (int)ids.size() <= max_mtp_lanes) ? MUX_MAX : 1)) ++i; else ids.erase(ids.begin() + (long)i);
        }
        if (ids.size() < 2) { if (!ids.empty()) decode_one(ids[0]); return; }

        const int n = (int)ids.size();
        std::vector<std::vector<int>> lane_drafts((size_t)n);
        std::vector<int> extra((size_t)n, 0);
        std::vector<int> mtp_lane_idx;
        std::vector<int> mtp_toks;
        std::vector<Engine::SeqState> mtp_st((size_t)n);
        std::vector<Engine::MuxRun> mtp_runs;
        if (mux_spec) {
            const int spare = std::max(0, MUX_MAX - n);
            std::vector<int> limits((size_t)n, 0);
            std::vector<std::array<double, 8>> chains((size_t)n);
            std::vector<int> mtp_draft_tok((size_t)n, -1);
            std::vector<float> mtp_draft_prob((size_t)n, 0.0f);

            // 1) ONE joint DMTP-5 pass across all ready greedy lanes (weights & 512 experts read once).
            if (use_joint_mtp && e.mtp.loaded && spare > 0 && n <= max_mtp_lanes) {
                for (int i = 0; i < n && (int)mtp_lane_idx.size() < 4; ++i) {
                    MuxReq& r = R.at(ids[(size_t)i]);
                    MuxSlot& s = S[(size_t)r.slot];
                    if (r.temp > 0.f || !ensure_spec_hist(r.slot) || !ensure_mtp_slot(r.slot) || !s.mtp_h_ready) continue;
                    if (s.mtp_pos + 1 >= MuxSlot::kMuxMtpCap) continue;
                    const int row = (int)mtp_lane_idx.size();
                    mtp_lane_idx.push_back(i);
                    mtp_toks.push_back(r.next);
                    CK(cudaMemcpyAsync(e.mtp.hid4 + (size_t)row * H, s.mtp_h_prev, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                    mtp_st[(size_t)i].d.resize(1);
                    mtp_st[(size_t)i].d[0] = s.mtp_d;
                    mtp_st[(size_t)i].pos = s.mtp_pos;
                    mtp_runs.push_back({&mtp_st[(size_t)i], row, 1});
                }
                if (!mtp_runs.empty()) {
                    const int mN = (int)mtp_runs.size();
                    e.mtp_forward_mux(mtp_toks.data(), e.mtp.hid4, mN, mtp_runs, nullptr);
                    nc_bf16_linear_f32(e.cb, e.mtp.out, e.mtp.head, e.mtp.d_lg, mN, 32768, H, e.st);
                    ncx::launch_top8_softmax(e.mtp.d_lg, mN, 32768, e.mtp.d_tp, e.mtp.d_tv, e.mtp.d_pm, e.st);
                    CK(cudaMemcpyAsync(e.mtp.h_tp, e.mtp.d_tp, (size_t)mN * 8 * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaMemcpyAsync(e.mtp.h_pm, e.mtp.d_pm, (size_t)mN * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    for (int row = 0; row < mN; ++row) {
                        const int i = mtp_lane_idx[(size_t)row];
                        MuxSlot& s = S[(size_t)R.at(ids[(size_t)i]).slot];
                        s.mtp_pos += 1;
                        mtp_draft_tok[(size_t)i] = e.mtp.ids32k[(size_t)e.mtp.h_tp[row * 8]];
                        mtp_draft_prob[(size_t)i] = e.mtp.h_pm[row];
                    }
                }
            }

            // 2) Per-lane candidate drafts: prefer LOOK (>=2 tokens), else joint DMTP-5 with real confidence.
            for (int i = 0; i < n; ++i) {
                MuxReq& r = R.at(ids[(size_t)i]);
                MuxSlot& s = S[(size_t)r.slot];
                if (r.temp > 0.f) continue;
                if (n > max_mtp_lanes && !s.spec_hist_ready) continue;
                if (!ensure_spec_hist(r.slot)) continue;
                const int max_k = std::min({spare, HIST_SLOTS - 1, r.max_new - r.gen - 1, e.max_ctx - s.pos - 2});
                if (max_k <= 0) continue;
                int look_avail = 0;
                std::vector<int> look_toks;
                if (r.spec) {
                    Spec2& sp = *r.spec;
                    if (sp.H.empty() || sp.H.back() != r.next) sp.H.push_back(r.next);
                    sp.look.sync(sp.H, sp.H.size() > 1 ? sp.H.size() - 2 : 0);
                    const int at = sp.look.find(sp.H);
                    if (at >= 0 && at + 1 < (int)sp.H.size()) {
                        look_avail = std::min(max_k, (int)sp.H.size() - (at + 1));
                        for (int j = 0; j < look_avail; ++j) look_toks.push_back(sp.H[(size_t)(at + 1 + j)]);
                    }
                }
                if (look_avail >= 2) {
                    lane_drafts[(size_t)i] = std::move(look_toks);
                    limits[(size_t)i] = look_avail;
                    double ch = 1.0;
                    for (int j = 0; j < 8; ++j) {
                        ch *= (j < look_avail ? 0.78 : 0.10);
                        chains[(size_t)i][(size_t)j] = ch;
                        s.joint_chain[(size_t)j] = 0.7 * s.joint_chain[(size_t)j] + 0.3 * ch;
                    }
                } else if (mtp_draft_tok[(size_t)i] >= 0) {
                    lane_drafts[(size_t)i].push_back(mtp_draft_tok[(size_t)i]);
                    limits[(size_t)i] = 1;
                    const double p0 = exp_acc(mtp_draft_prob[(size_t)i]);
                    chains[(size_t)i][0] = p0;
                    for (int j = 1; j < 8; ++j) chains[(size_t)i][(size_t)j] = 0.0;
                    s.joint_chain[0] = 0.7 * s.joint_chain[0] + 0.3 * p0;
                }
            }

            // 3) PlanJointDrafts (MBufo Inkling v1.6.0): maximize expected tokens/ms across active lanes.
            const int drafted = (int)mtp_runs.size();
            if (mux_joint && spare > 0) {
                std::vector<int> len((size_t)n, 0), best_len((size_t)n, 0);
                int rows = n;
                double tokens = (double)n;
                double best_rate = tokens / (pass_ms(rows) + draft_ms(drafted));
                while (rows < MUX_MAX) {
                    int pick = n;
                    double gain = 0.0;
                    for (int i = 0; i < n; ++i) {
                        if (len[(size_t)i] < limits[(size_t)i] && chains[(size_t)i][(size_t)len[(size_t)i]] > gain) {
                            pick = i;
                            gain = chains[(size_t)i][(size_t)len[(size_t)i]];
                        }
                    }
                    if (pick == n) break;
                    ++len[(size_t)pick];
                    ++rows;
                    tokens += gain;
                    const double rate = tokens / (pass_ms(rows) + draft_ms(drafted));
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_len = len;
                    }
                }
                extra = best_len;
            } else if (spare > 0) {
                for (int i = 0; i < n; ++i) extra[(size_t)i] = std::min(limits[(size_t)i], spare / n + (i < spare % n ? 1 : 0));
            }
        }

        for (int id : ids) {
            MuxReq& r = R.at(id);
            if (!r.mtp) continue;
            if (!r.spec) { r.mtp = false; continue; }
            activate(r.slot);
            mtp_kv_only(e, &r.next, e.mtp.h_prev, 1);
        }
        stash();
        std::vector<Engine::SeqState> st((size_t)n);
        std::vector<Engine::MuxRun> runs;
        std::vector<int> toks;
        std::vector<int> row0((size_t)n, 0);
        bool greedy = false;
        for (int i = 0; i < n; ++i) {
            const MuxSlot& s = S[(size_t)R.at(ids[(size_t)i]).slot];
            st[(size_t)i].g = s.g;
            st[(size_t)i].d = s.d;
            st[(size_t)i].pos = s.pos;
            row0[(size_t)i] = (int)toks.size();
            const int nt = 1 + extra[(size_t)i];
            runs.push_back({&st[(size_t)i], row0[(size_t)i], nt});
            toks.push_back(R.at(ids[(size_t)i]).next);
            for (int j = 0; j < extra[(size_t)i]; ++j) toks.push_back(lane_drafts[(size_t)i][(size_t)j]);
            greedy |= R.at(ids[(size_t)i]).temp <= 0.f;
        }
        const int total_rows = (int)toks.size();
        static const bool spec_cpu = std::getenv("NCX_SPEC_CPU") && std::atoi(std::getenv("NCX_SPEC_CPU")) != 0;
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
        e.cpu_experts_on = cpu_base && (!greedy || spec_cpu || total_rows == n);
        e.mux = &runs;
        const int pos_act = e.pos;
        e.pos = 0;
        e.forward(toks.data(), total_rows);
        e.pos = pos_act;
        e.mux = nullptr;
        e.cpu_experts_on = cpu_base;
        e.logits(0, total_rows);
        int am[MUX_MAX] = {};
        for (int i = 0; i < n; ++i) {
            if (R.at(ids[(size_t)i]).temp <= 0.f) {
                const int nt = 1 + extra[(size_t)i];
                for (int j = 0; j < nt; ++j) {
                    const int ridx = row0[(size_t)i] + j;
                    nc_argmax_f32(e.d_logits + (size_t)ridx * VOCAB, VOCAB, e.d_amax_id + ridx, e.d_amax_val + ridx, e.st);
                }
            }
        }
        if (greedy) CK(cudaMemcpyAsync(am, e.d_amax_id, (size_t)total_rows * 4, cudaMemcpyDeviceToHost, e.st));
        for (int i = 0; i < n; ++i)
            if (R.at(ids[(size_t)i]).temp > 0.f)
                CK(cudaMemcpyAsync(rows.data() + (size_t)i * VOCAB, e.d_logits + (size_t)row0[(size_t)i] * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        for (int i = 0; i < n; ++i) {
            MuxSlot& sl = S[(size_t)R.at(ids[(size_t)i]).slot];
            if (R.at(ids[(size_t)i]).mtp) CK(cudaMemcpyAsync(e.mtp.h_prev, e.d_final_h + (size_t)row0[(size_t)i] * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            if (mux_spec && n <= max_mtp_lanes && e.mtp.loaded && ensure_mtp_slot(R.at(ids[(size_t)i]).slot)) {
                CK(cudaMemcpyAsync(sl.mtp_h_prev, e.d_final_h + (size_t)row0[(size_t)i] * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                sl.mtp_h_ready = true;
            }
        }
        CK(cudaStreamSynchronize(e.st));
        const uint64_t dh = e.tier.hits - h0, dm = e.tier.misses - m0;
        std::vector<std::vector<int>> emitted((size_t)n);
        for (int i = 0; i < n; ++i) {
            MuxReq& r = R.at(ids[(size_t)i]);
            MuxSlot& s = S[(size_t)r.slot];
            const int k = extra[(size_t)i];
            int n_acc = 0;
            if (r.temp > 0.f) {
                emitted[(size_t)i].push_back(mux_sample(rows.data() + (size_t)i * VOCAB, r.temp, r.top_p, r.min_p, r.top_k, r.rng));
            } else {
                while (n_acc < k && am[row0[(size_t)i] + n_acc] == lane_drafts[(size_t)i][(size_t)n_acc]) ++n_acc;
                for (int j = 0; j <= n_acc; ++j) emitted[(size_t)i].push_back(am[row0[(size_t)i] + j]);
                if (k > 0 && n_acc < k) {
                    nc_rollback_copy(s.d_spec_rb, e.mtp.n_rb, n_acc, e.mtp.rb_max, e.st);
                }
            }
            if (mux_spec && e.mtp.loaded && s.mtp_alloc_done && !s.mtp_alloc_failed && n_acc > 0) {
                CK(cudaMemcpyAsync(s.mtp_h_prev, e.d_final_h + (size_t)(row0[(size_t)i] + n_acc) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                s.mtp_h_ready = true;
            }
            const int adv = 1 + n_acc;
            for (int j = 0; j < adv; ++j) s.conv.live.push_back(toks[(size_t)(row0[(size_t)i] + j)]);
            if (r.slot == act) e.pos += adv;
            s.pos += adv;
            r.hits += dh / (uint64_t)n;
            r.looks += (dh + dm) / (uint64_t)n;
            if (r.spec) {
                for (int t : emitted[(size_t)i]) { r.spec->H.push_back(t); r.spec->note_token(t, false); }
            }
        }
        if (mux_spec) CK(cudaStreamSynchronize(e.st));
        for (int i = 0; i < n; ++i) {
            for (int t : emitted[(size_t)i]) if (emit(ids[(size_t)i], t)) break;
        }
    }
    // the last running request moves to the resident slot, so the expert cache is whole again
    void go_home(int id) {
        MuxReq& r = R.at(id);
        activate(0);
        if (!S[0].conv.live.empty()) park(take_conv(false));
        S[0].conv = MuxConv();
        S[0].conv.id = ++conv_seq;
        activate(r.slot);
        const bool own = S[(size_t)act].conv.id == mtp_conv;
        add_ckpt(true);
        const int cid = S[(size_t)act].conv.id;
        MuxConv c = take_conv(true);
        drop_kv();
        S[(size_t)act].req = -1;
        r.slot = 0;
        activate(0);
        multi();
        if (!unpark(c, 0)) { std::fprintf(stderr, "[mux] internal error: no resident room\n"); std::exit(9); }
        S[0].conv.id = cid;
        S[0].req = id;
        e.mtp.loaded = mtp_loaded && own;
        if (own) e.mtp.mpos = mtp_pos;
        for (auto& k : S[0].conv.cks) if (k.toks.size() == S[0].conv.live.size()) { ncx_ckpt_restore(e, k); break; }
        if (own) mtp_pos = e.mtp.mpos;
        std::fprintf(stderr, "[mux] request %ld is alone: moved to the resident slot at %d tokens\n", r.rid, e.pos);
    }
};

static int run_serve_mux(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis, int N) {
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        std::set<long> stops;
        std::atomic<int> nstop{0};
        bool eof = false;
    };
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread rd([qp]() {
        Q& q = *qp;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            const bool quit = ln == "QUIT" || ln == "EXIT";
            {
                std::lock_guard<std::mutex> lk(q.mu);
                if (ln.rfind("STOP", 0) == 0) { q.stops.insert(ln.size() > 5 ? std::atol(ln.c_str() + 5) : -1); q.nstop.store((int)q.stops.size()); }
                else if (quit) q.eof = true;
                else q.cmds.push_back(ln);
            }
            q.cv.notify_one();
            if (quit) break;
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d mux=%d\n",
                VOCAB, tmax, e.tier.nslots, (int)e.pack.experts.size(), e.tier.nslots, (int)e.pack.experts.size(), 0, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, prefix_cache ? 1 : 0, N);
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);
    e.reset();
    Mux m(e, tmax, N, max_ckpts, prefix_cache, vis);
    double owed = 0;  // decode time the running requests are due after a prefill chunk
    auto is_stopped = [&](long rid) { std::lock_guard<std::mutex> lk(q.mu); return q.stops.count(rid) != 0; };
    for (;;) {
        std::deque<std::string> in;
        std::set<long> stops;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            if (m.R.empty()) q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof || !q.stops.empty(); });
            if (q.eof) break;
            in.swap(q.cmds);
            stops.swap(q.stops);
            q.nstop.store(0);
        }
        for (auto& l : in) if (l.rfind("GEN ", 0) == 0) m.parse(l);
        if (!stops.empty()) {
            std::vector<int> v;
            for (auto& r : m.R) if (stops.count(-1) || stops.count(r.second.rid)) v.push_back(r.first);
            for (int id : v) {
                MuxReq& r = m.R.at(id);
                if (r.enc.valid()) r.enc.wait();
                for (size_t i = 0; i < m.parked.size(); ++i) if (m.parked[i].id == -id) { m.parked.erase(m.parked.begin() + (long)i); break; }
                if (r.ph == MuxReq::PREFILL) r.pp_ms = (now_s() - r.t0) * 1000.0;
                m.done(id, "stopped");
            }
        }
        m.encode_step();
        // first come, first served: nobody overtakes a request that waits for room
        for (;;) {
            int id = -1;
            for (auto& r : m.R) if (r.second.ph == MuxReq::WAIT) { id = r.first; break; }
            if (id < 0 || !m.admit(id)) break;
        }
        std::vector<int> P, D;
        for (auto& r : m.R) if (r.second.ph == MuxReq::PREFILL) P.push_back(r.first); else if (r.second.ph == MuxReq::DECODE) D.push_back(r.first);
        const double t = now_s();
        if (!P.empty() && (D.empty() || owed <= 0)) {
            int b = P[0];
            for (int id : P) {
                const MuxReq &x = m.R.at(id), &y = m.R.at(b);
                if (x.served < y.served || (x.served == y.served && x.ids.size() - (size_t)x.o < y.ids.size() - (size_t)y.o)) b = id;
            }
            m.prefill(b, is_stopped);
            if (!D.empty()) owed = m.share * (now_s() - t);
        } else if (!D.empty()) {
            if (m.R.size() == 1 && m.R.at(D[0]).slot != 0 && t - m.solo_since > 0.5) m.go_home(D[0]);
            m.decode(D);
            owed = P.empty() ? 0 : owed - (now_s() - t);
        } else if (!m.R.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(2));  // a picture is being encoded
        const double nw = now_s();
        for (auto& kv : m.R) {  // sign of life of the requests that wait
            MuxReq& r = kv.second;
            if (r.ph == MuxReq::DECODE || nw - r.last_line < 2.0) continue;
            m.line(r, "PP %d %d %.2f %.2f", r.o, (int)r.ids.size(), r.t0 > 0 ? (nw - r.t0) * 1000.0 : 0.0, r.t0 > 0 && r.o > r.reused ? (r.o - r.reused) / (nw - r.t0) : 0.0);
            r.last_line = nw;
        }
        m.flush();
    }
    for (auto& r : m.R) if (r.second.enc.valid()) r.second.enc.wait();
    rd.detach();
    return 0;
}
