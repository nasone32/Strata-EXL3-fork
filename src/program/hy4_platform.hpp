#pragma once

#include <sys/stat.h>

#if defined(_WIN32)
#include "strata/platform/windows_file.hpp"
#else
#include <unistd.h>
#endif

namespace strata::hy4_platform {

enum class PathType { Missing, Directory, File, Other };

inline PathType path_type(const char* path) {
#if defined(_WIN32)
    struct __stat64 info{};
    if (::_stat64(path, &info) != 0) return PathType::Missing;
    if ((info.st_mode & _S_IFMT) == _S_IFDIR) return PathType::Directory;
    if ((info.st_mode & _S_IFMT) == _S_IFREG) return PathType::File;
#else
    struct stat info{};
    if (::stat(path, &info) != 0) return PathType::Missing;
    if (S_ISDIR(info.st_mode)) return PathType::Directory;
    if (S_ISREG(info.st_mode)) return PathType::File;
#endif
    return PathType::Other;
}

inline bool is_directory(const char* path) {
    return path_type(path) == PathType::Directory;
}

inline long page_size() {
#if defined(_WIN32)
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return static_cast<long>(info.dwPageSize);
#else
    return ::sysconf(_SC_PAGESIZE);
#endif
}

} // namespace strata::hy4_platform
