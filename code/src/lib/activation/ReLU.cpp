#include <activation/ReLU.h>

namespace dnn {

double ReLU::activation(double x) { return x < 0 ? 0 : x; }
double ReLU::activationBackwards(double x) { return x > 0 ? 1 : 0; }
std::string ReLU::getName() const { return "relu"; }

} // namespace dnn
