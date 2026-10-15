#pragma once

#include "export.hpp"
#include <string>

#define BLUESEAL_VERSION_MAJOR 1
#define BLUESEAL_VERSION_MINOR 0
#define BLUESEAL_VERSION_PATCH 0
#define BLUESEAL_VERSION_STRING "1.0.0"

namespace blueseal {

inline std::string get_version() {
    return BLUESEAL_VERSION_STRING;
}

}  // namespace blueseal
