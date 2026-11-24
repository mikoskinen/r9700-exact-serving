/* ckdisk.cpp -- see ckdisk.h (IDEAS track lever SDT). */
#include "mem/ckdisk.h"

#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace rad {

CkDisk::~CkDisk() { close(); }

int CkDisk::open(const std::string& path, int64_t cap_bytes, int64_t slot_bytes) {
    close();
    if (path.empty() || slot_bytes <= 0) return RAD_E_INVAL;
    stride_ = (slot_bytes + 4095) / 4096 * 4096;
    n_ext_ = cap_bytes / stride_;
    if (n_ext_ < 1) return RAD_E_INVAL;
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd_ < 0) return RAD_E_IO;
    slot_bytes_ = slot_bytes;
    ext_.assign((size_t)n_ext_, Ext{});
    seq_ = 0;
    stop_ = false;
    busy_ = 0;
    writer_ = std::thread([this] { run(); });
    return RAD_OK;
}

void CkDisk::close() {
    if (writer_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        writer_.join();
    }
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    ext_.clear();
    q_.clear();
    done_.clear();
    n_ext_ = 0;
}

int32_t CkDisk::claim(uint64_t tag, uint64_t* evicted_tag) {
    *evicted_tag = 0;
    if (fd_ < 0) return -1;
    int32_t pick = -1;
    for (int64_t i = 0; i < n_ext_; ++i)
        if (ext_[(size_t)i].state == 0) { pick = (int32_t)i; break; }
    if (pick < 0) {   /* the oldest written */
        uint64_t best = UINT64_MAX;
        for (int64_t i = 0; i < n_ext_; ++i)
            if (ext_[(size_t)i].state == 2 && ext_[(size_t)i].seq < best) { best = ext_[(size_t)i].seq; pick = (int32_t)i; }
        if (pick < 0) return -1;
        *evicted_tag = ext_[(size_t)pick].tag;
        ++overwritten;
    }
    Ext& e = ext_[(size_t)pick];
    e.tag = tag;
    e.state = 1;
    e.seq = ++seq_;
    return pick;
}

void CkDisk::write_async(int32_t ext, uint64_t tag, const void* src) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        q_.push_back(Job{ ext, tag, src });
        ++busy_;
    }
    cv_.notify_one();
}

void CkDisk::run() {
    for (;;) {
        Job j{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;   /* stop_ with nothing left */
            j = q_.front();
            q_.pop_front();
        }
        const char* p = (const char*)j.src;
        int64_t left = slot_bytes_, off = (int64_t)j.ext * stride_;
        bool ok = true;
        while (left > 0) {
            const ssize_t w = ::pwrite(fd_, p, (size_t)left, (off_t)off);
            if (w <= 0) { ok = false; break; }
            p += w; off += w; left -= w;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_.push_back(Done{ j.tag, j.ext, ok });
            --busy_;
        }
        cv_idle_.notify_all();
    }
}

std::vector<CkDisk::Done> CkDisk::done() {
    std::vector<Done> out;
    {
        std::lock_guard<std::mutex> lk(mu_);
        out.swap(done_);
    }
    for (const Done& d : out) {
        if (d.ext < 0 || d.ext >= n_ext_) continue;
        Ext& e = ext_[(size_t)d.ext];
        if (e.tag != d.tag || e.state != 1) continue;   /* claimed again since (not possible while writing) */
        if (d.ok) { e.state = 2; ++writes; } else { e.state = 0; e.tag = 0; ++write_fail; }
    }
    return out;
}

void CkDisk::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_idle_.wait(lk, [&] { return busy_ == 0; });
}

bool CkDisk::read(int32_t ext, uint64_t tag, void* dst) {
    if (fd_ < 0 || ext < 0 || ext >= n_ext_) return false;
    const Ext& e = ext_[(size_t)ext];
    if (e.state != 2 || e.tag != tag) { ++read_fail; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    char* p = (char*)dst;
    int64_t left = slot_bytes_, off = (int64_t)ext * stride_;
    while (left > 0) {
        const ssize_t r = ::pread(fd_, p, (size_t)left, (off_t)off);
        if (r <= 0) { ++read_fail; return false; }
        p += r; off += r; left -= r;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rate_[n_rate_ % 3] = ms > 0 ? (double)slot_bytes_ / ms : 0.0;
    ++n_rate_;
    ++reads;
    return true;
}

void CkDisk::release(int32_t ext, uint64_t tag) {
    if (ext < 0 || ext >= n_ext_) return;
    Ext& e = ext_[(size_t)ext];
    if (e.tag != tag || e.state != 2) return;   /* a writing extent is released by its completion's owner */
    e.state = 0;
    e.tag = 0;
}

double CkDisk::read_ms_est() const {
    /* the median of the last three measured reads; 2 GB/s (2e6 bytes / ms) before any */
    std::vector<double> r;
    for (int i = 0; i < std::min(n_rate_, 3); ++i)
        if (rate_[i] > 0) r.push_back(rate_[i]);
    double rate = 2e6;
    if (!r.empty()) { std::sort(r.begin(), r.end()); rate = r[r.size() / 2]; }
    return (double)slot_bytes_ / rate;
}

bool CkDisk::pays(int64_t tokens, double tok_per_s) const {
    if (tokens <= 0 || tok_per_s <= 0) return false;
    const double prefill_ms = (double)tokens / tok_per_s * 1e3;
    return read_ms_est() < 0.5 * prefill_ms;
}

}  /* namespace rad */
