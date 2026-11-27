/* fatal_hook.h -- tp8 loop D159 (lever NTO): one function rad::fatal calls after its message and
 * before _exit, on the thread that called fatal (any thread, any lock held: it must not lock or
 * allocate). Null (the default) = none. The n-gram table share installs it under
 * RADIANCE_NGRAM_ORPHAN >= 1 (core/format/table_share.h). */
#pragma once

namespace rad {

void set_fatal_hook(void (*hook)());

}  /* namespace rad */
