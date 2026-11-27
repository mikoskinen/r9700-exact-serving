/* table_copy.cpp -- see table_copy.h. */
#include "table_copy.h"

#include "../rad_internal.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <thread>
#include <vector>

namespace rad {

int table_copy_check(const uint8_t* src, int64_t n, const uint8_t* buf, std::string* why) {
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    const int64_t probe = std::min<int64_t>(n, 4096);
    bool same = std::memcmp(buf, src, (size_t)probe) == 0 &&
                std::memcmp(buf + n - probe, src + n - probe, (size_t)probe) == 0;
    for (int64_t o = 0; same && o + 4096 <= n; o += std::max<int64_t>(n / 64, 4096))
        same = std::memcmp(buf + o, src + o, 4096) == 0;
    if (!same) {
        *why = "the copy does not match the container's mapping";
        return RAD_E_IO;
    }
    return RAD_OK;
}

int table_copy_fill(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    uint8_t* buf, std::string* why) {
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    const int64_t huge = (int64_t)2 << 20;

    /* One reader per hardware thread up to 16, each reading its own contiguous span in 64 MiB
     * pieces: a drive serves 16 queued reads at full rate, and spans keep each reader
     * sequential. */
    const int nt = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const int64_t piece = (int64_t)64 << 20;
    const int64_t span = ((n + nt - 1) / nt + huge - 1) & ~(huge - 1);
    std::atomic<int> err{RAD_OK};
    std::vector<std::thread> rd;
    for (int i = 0; i < nt; ++i) {
        const int64_t lo = (int64_t)i * span, hi = std::min(n, lo + span);
        if (lo >= hi) break;
        rd.emplace_back([&, lo, hi] {
            for (int64_t o = lo; o < hi && err.load() == RAD_OK; o += piece) {
                const int64_t b = std::min(piece, hi - o);
                const int rc = file.read_at(buf + o, b, foff + o);
                if (rc < 0) { err.store(rc); return; }
                file.drop_range(foff + o, b);
            }
        });
    }
    for (std::thread& t : rd) t.join();

    if (err.load() != RAD_OK) {
        *why = fmt("reading the container failed (%s)", rad_strerror(err.load()));
        return RAD_E_IO;
    }
    return table_copy_check(src, n, buf, why);
}

int table_copy_diff(const RadFile& file, int64_t n, int64_t foff, const uint8_t* buf,
                    int64_t* pages, int64_t* first, int64_t* last, int64_t* bytes,
                    std::string* why) {
    if (!why || !buf || !pages || !first || !last || !bytes || n <= 0) return RAD_E_INVAL;
    const int64_t huge = (int64_t)2 << 20, page = 4096;
    const int nt = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const int64_t piece = (int64_t)64 << 20;
    const int64_t span = ((n + nt - 1) / nt + huge - 1) & ~(huge - 1);
    std::atomic<int> err{RAD_OK};
    std::atomic<int64_t> np{0}, nb{0}, lo_page{INT64_MAX}, hi_page{-1};
    std::vector<std::thread> rd;
    for (int i = 0; i < nt; ++i) {
        const int64_t lo = (int64_t)i * span, hi = std::min(n, lo + span);
        if (lo >= hi) break;
        rd.emplace_back([&, lo, hi] {
            std::vector<uint8_t> tmp((size_t)std::min(piece, hi - lo));
            int64_t p_n = 0, b_n = 0, p_lo = INT64_MAX, p_hi = -1;
            for (int64_t o = lo; o < hi && err.load() == RAD_OK; o += piece) {
                const int64_t b = std::min(piece, hi - o);
                const int rc = file.read_at(tmp.data(), b, foff + o);
                if (rc < 0) { err.store(rc); return; }
                file.drop_range(foff + o, b);
                for (int64_t q = 0; q < b; q += page) {
                    const int64_t m = std::min(page, b - q);
                    if (std::memcmp(tmp.data() + q, buf + o + q, (size_t)m) == 0) continue;
                    ++p_n;
                    p_lo = std::min(p_lo, o + q);
                    p_hi = std::max(p_hi, o + q);
                    for (int64_t k = 0; k < m; ++k) b_n += tmp[(size_t)(q + k)] != buf[o + q + k];
                }
            }
            np.fetch_add(p_n);
            nb.fetch_add(b_n);
            int64_t cur = lo_page.load();
            while (p_lo < cur && !lo_page.compare_exchange_weak(cur, p_lo)) {}
            cur = hi_page.load();
            while (p_hi > cur && !hi_page.compare_exchange_weak(cur, p_hi)) {}
        });
    }
    for (std::thread& t : rd) t.join();
    if (err.load() != RAD_OK) {
        *why = fmt("reading the container failed (%s)", rad_strerror(err.load()));
        return RAD_E_IO;
    }
    *pages = np.load();
    *bytes = nb.load();
    *first = *pages > 0 ? lo_page.load() : -1;
    *last = *pages > 0 ? hi_page.load() : -1;
    return RAD_OK;
}

int table_copy_make(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    TableCopy* out, std::string* why) {
    if (!out || !why || !src || n <= 0) return RAD_E_INVAL;
    *out = TableCopy{};
    const size_t huge = (size_t)2 << 20;
    const size_t sz = ((size_t)n + huge - 1) & ~(huge - 1);
    void* m = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                     -1, 0);
    if (m == MAP_FAILED) {
        *why = fmt("mmap of %s: %s", humanb((int64_t)sz).c_str(), std::strerror(errno));
        return RAD_E_NOMEM;
    }
    (void)::madvise(m, sz, MADV_HUGEPAGE);
    if (::mlock2(m, sz, MLOCK_ONFAULT) != 0) {
        *why = fmt("mlock2 of %s: %s", humanb((int64_t)sz).c_str(), std::strerror(errno));
        ::munmap(m, sz);
        return RAD_E_NOMEM;
    }
    const int rc = table_copy_fill(file, src, n, foff, static_cast<uint8_t*>(m), why);
    if (rc != RAD_OK) {
        ::munlock(m, sz);
        ::munmap(m, sz);
        return rc;
    }
    out->base = m;
    out->bytes = sz;
    return RAD_OK;
}

int table_file_open(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    const std::string& path, TableCopy* out, bool* filled, std::string* why) {
    if (!out || !filled || !why || !src || n <= 0 || path.empty()) return RAD_E_INVAL;
    *out = TableCopy{};
    *filled = false;
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || st.st_size != n) {
        const std::string tmp = path + ".part";
        const int fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            *why = fmt("creating %s: %s", tmp.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        void* m = MAP_FAILED;
        if (::ftruncate(fd, (off_t)n) == 0)
            m = ::mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            *why = fmt("sizing %s to %s: %s", tmp.c_str(), humanb(n).c_str(), std::strerror(errno));
            ::close(fd);
            ::unlink(tmp.c_str());
            return RAD_E_IO;
        }
        int rc = table_copy_fill(file, src, n, foff, static_cast<uint8_t*>(m), why);
        if (rc == RAD_OK && (::msync(m, (size_t)n, MS_SYNC) != 0 || ::fsync(fd) != 0)) {
            *why = fmt("writing %s: %s", tmp.c_str(), std::strerror(errno));
            rc = RAD_E_IO;
        }
        ::munmap(m, (size_t)n);
        ::close(fd);
        if (rc == RAD_OK && ::rename(tmp.c_str(), path.c_str()) != 0) {
            *why = fmt("renaming %s: %s", tmp.c_str(), std::strerror(errno));
            rc = RAD_E_IO;
        }
        if (rc != RAD_OK) {
            ::unlink(tmp.c_str());
            return rc;
        }
        *filled = true;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *why = fmt("opening %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    void* m = ::mmap(nullptr, (size_t)n, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) {
        *why = fmt("mapping %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    if (!*filled) {
        const int rc = table_copy_check(src, n, static_cast<const uint8_t*>(m), why);
        if (rc != RAD_OK) {
            ::munmap(m, (size_t)n);
            *why = fmt("%s does not match the container (%s); remove it and it is filled again",
                       path.c_str(), why->c_str());
            return rc;
        }
    }
    *out = TableCopy{ m, (size_t)n };
    return RAD_OK;
}

void table_copy_free(TableCopy* c) {
    if (!c || !c->base) return;
    ::munlock(c->base, c->bytes);
    ::munmap(c->base, c->bytes);
    *c = TableCopy{};
}

}  /* namespace rad */
