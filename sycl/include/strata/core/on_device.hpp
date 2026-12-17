#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

namespace strata::core {

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) try {
        int cur = 0;
        if (device >= 0 &&
            DPCT_CHECK_ERROR(cur = dpct::get_current_device_id()) == 0 &&
            cur != device && DPCT_CHECK_ERROR(dpct::select_device(device)) == 0)
            previous = cur;
    }
    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }
    ~OnDevice() { if (previous >= 0) dpct::select_device(previous); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}
