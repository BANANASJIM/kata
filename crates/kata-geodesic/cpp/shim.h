// Shared by the C interfaces in this folder.
#pragma once

#include <cstddef>
#include <cstring>

inline void copy_error(const char* text, char* error, size_t length) {
    if (length == 0)
        return;
    std::strncpy(error, text, length - 1);
    error[length - 1] = '\0';
}
