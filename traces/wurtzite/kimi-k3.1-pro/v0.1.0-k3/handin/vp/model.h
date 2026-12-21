#pragma once
#include <cstdint>

struct DeviceModel {
    DeviceModel();
    ~DeviceModel();
    void write(uint32_t address, uint32_t value);
    uint32_t read(uint32_t address);
private:
    struct Impl;
    Impl* impl;
};
