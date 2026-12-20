/*
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    */

// Runtime model download (same scheme as the KWS component): when the default model directory
// misses files, fetch the release from archive.spacemit.com, check its SHA256 before unpacking,
// and use only the curl / tar / sha256sum (or shasum) commands so libspacemit-intent gains no link dependency.

#ifndef INTENT_MODEL_FETCH_HPP
#define INTENT_MODEL_FETCH_HPP

#include <string>
#include <vector>

namespace spacemit_intent {

// A release: url points at an archive or a bare file holding required_files.
// When is_bare_file is true, url points directly at required_files[0] (a bare
// file such as a .gguf); no unpacking is performed. When false (default), url
// is a tar.gz whose top-level <name>/ directory holds required_files.
struct ModelRelease {
    std::string name;
    std::string url;
    std::string sha256;                       // SHA256 of the archive or bare file, lower-case hex
    std::vector<std::string> required_files;  // the first one is installed last: present means complete
    bool is_bare_file = false;                // true: url is a bare file (e.g. .gguf); false: tar.gz bundle
};

// The default Laya release, installed in $HOME/.cache/models/intent/<name>.
ModelRelease defaultModelRelease();

// The default Kev release. URL and SHA256 are set when the model is published
// to archive.spacemit.com; until then the sha256 field is empty and automatic
// download is disabled regardless of SPACEMIT_INTENT_DOWNLOAD.
ModelRelease kevModelRelease();

// Make sure model_dir holds release.required_files. If any is missing, reinstall the whole release:
// download into a temporary directory beside model_dir, refuse to unpack on a SHA256 mismatch, then
// rename the files into model_dir one by one. Returns false with *error set (never throws); files
// already in model_dir are left alone. The first download blocks the caller: the default release
// is a 0.7 GB archive that unpacks to 1.0 GB, and both sit beside model_dir until the install ends.
// Offline it fails after about 10 s; a stalled transfer (under 1 KB/s) fails after a minute.
bool ensureModel(const ModelRelease& release, const std::string& model_dir, std::string* error);

// SPACEMIT_INTENT_DOWNLOAD=0 / off / false / no turns the automatic download off.
bool modelDownloadEnabled();

}  // namespace spacemit_intent

#endif  // INTENT_MODEL_FETCH_HPP
