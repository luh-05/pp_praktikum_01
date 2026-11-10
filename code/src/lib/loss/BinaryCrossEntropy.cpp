#include <loss/BinaryCrossEntropy.h>

#include <MathUtils.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace dnn {

std::string BinaryCrossEntropy::getName() const {
  return "binary_cross_entropy";
}
double BinaryCrossEntropy::getCostValue(
    const std::vector<double> &predictedOutput,
    const std::vector<double> &actualOutput) const {
  const auto n = predictedOutput.size();

  auto p = std::vector<double>(n);
  auto q = std::vector<double>(n);
  auto r = std::vector<double>(n);

  for (size_t i = 0; i < n; i++) {
    const auto clampProp = this->clampProbability(predictedOutput.at(i));

    auto &a = p.at(i);
    a = std::log(clampProp);

    auto &b = q.at(i);
    b = std::log(1 - clampProp);

    auto &c = r.at(i);
    c = 1 - actualOutput.at(i);
  }

  return -((dotProduct(actualOutput, p) + dotProduct(r, q)) / n);
}

double BinaryCrossEntropy::getAccuracyValue(
    const std::vector<double> &predictedOutput,
    const std::vector<double> &actualOutput) const {
  const auto n = predictedOutput.size();

  auto v = std::vector<double>(n);

  for (size_t i = 0; i < n; i++) {
    auto &vi = v.at(i);
    vi = predictedOutput.at(i) > 0.5 ? 1.0 : 0.0;
  }

  // why
  double correct = 0;
  for (size_t i = 0; i < n; i++) {
    const auto &vi = v.at(i);

    correct += vi == actualOutput.at(i);
  }

  return correct / n;
}

std::vector<double>
BinaryCrossEntropy::getGradient(const std::vector<double> &predictedOutput,
                                const std::vector<double> &actualOutput) const {
  const auto n = predictedOutput.size();

  auto g = std::vector<double>(n);

  for (size_t i = 0; i < n; i++) {
    auto &gi = g.at(i);

    const auto &actOut = actualOutput.at(i);
    const auto &predOut = predictedOutput.at(i);
    const auto clampProb = this->clampProbability(predOut);

    gi = -((actOut / clampProb) - ((1 - actOut) / (1 - clampProb))) / n;
  }

  return g;
}

} // namespace dnn
