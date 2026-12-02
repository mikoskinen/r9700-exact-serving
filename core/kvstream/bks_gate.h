/* bks_gate.h -- lever BKS's architecture gate (02.12.2026 fix; GO-BKS gpu03 refused the served start).
 *
 * The rule A argument of lever BKS rests on the ARCHITECTURE PLUGIN's ops addressing the dense-read block keys through the block
 * table alone (qwen4exp_fp8's QSA indexer: qsa_work / qsa_block_key / qsa_score / qsa_score_part). The first gate compared the
 * MODEL's arch id with "qwen4exp_fp8", but the model declares arch "qwen4exp" and the loader picks the plugin by (arch, quant): the
 * served start reports arch=qwen4exp, plugin qwen4exp_fp8. The gate now takes the plugin the loader SELECTED, by its declared name
 * (the plugin's registration name, not a file name), and the model's arch id it was selected for. */
#pragma once
#include <cstring>
#include <string>

namespace rad {

inline bool bks_arch_ok(const char* model_arch_id, const std::string& arch_plugin) {
    return model_arch_id && std::strcmp(model_arch_id, "qwen4exp") == 0 && arch_plugin == "qwen4exp_fp8";
}

}  // namespace rad
