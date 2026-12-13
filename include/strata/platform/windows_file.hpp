#pragma once

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <io.h>

namespace strata::platform {

inline int open_read_only(const char* path) {
    return ::_open(path, _O_RDONLY | _O_BINARY | _O_RANDOM);
}

// Explicit offsets keep independent reads on a shared descriptor from racing on its file position.
inline int64_t read_at(int fd, void* buffer, size_t bytes, uint64_t offset) {
    const HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (file == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    size_t done = 0;
    while (done < bytes) {
        const DWORD want = static_cast<DWORD>((std::min)(bytes - done, size_t(1) << 30));
        const uint64_t at = offset + done;
        OVERLAPPED operation{};
        operation.Offset = static_cast<DWORD>(at);
        operation.OffsetHigh = static_cast<DWORD>(at >> 32);
        DWORD got = 0;
        if (!ReadFile(file, static_cast<char*>(buffer) + done, want, &got, &operation)) {
            if (GetLastError() == ERROR_HANDLE_EOF) break;
            errno = EIO;
            return done ? static_cast<int64_t>(done) : -1;
        }
        if (!got) break;
        done += got;
    }
    return static_cast<int64_t>(done);
}

} // namespace strata::platform
#endif
