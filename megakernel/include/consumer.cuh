// From Hazy Research's Megakernels (include/consumer.cuh, MIT, see LICENSE); unchanged.
#pragma once

#include "kittens.cuh"
#include "util.cuh"

MAKE_WORKER(consumer, TEVENT_CONSUMER_START, true)