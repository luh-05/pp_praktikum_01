#include <activation/LeakyReLU.h>

namespace dnn {

double LeakyReLU::activation(double x) { return x < 0 ? 0.01 * x : x; }
double LeakyReLU::activationBackwards(double x) { return x > 0 ? 1 : 0.01; }
std::string LeakyReLU::getName() const { return "leaky_relu"; }

} // namespace dnn
