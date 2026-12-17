#pragma once
#include <sys/mman.h>
#ifndef MAP_HUGETLB
#define MAP_HUGETLB MAP_FIXED
#endif
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE (-1)
#endif
