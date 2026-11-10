#include <Layer.h>

#include <MathUtils.h>

#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

namespace dnn {

Layer::Layer(uint64_t id, uint64_t seed, uint64_t layerInputSize,
             uint64_t layerOutputSize, ActivationFunction *activationFunction,
             std::string name)
    : id(id), name(std::move(name)), seed(seed), layerInputSize(layerInputSize),
      layerOutputSize(layerOutputSize), activationFunction(activationFunction) {
  accumulatedDWeights.assign(layerOutputSize,
                             std::vector<double>(layerInputSize, 0.0));
  accumulatedDBias.assign(layerOutputSize, 0.0);
}

Layer::~Layer() { delete activationFunction; }

void Layer::init() {
  std::mt19937 randomGenerator(seed);

  // Glorot/Xavier uniform initialization:
  // scales the weight range by fan-in/fan-out so pre-activation variance stays
  // roughly O(1) regardless of layer width, instead of growing with
  // layerInputSize the way a fixed
  // [-1, 1] range does.
  const double limit =
      std::sqrt(6.0 / static_cast<double>(layerInputSize + layerOutputSize));
  std::uniform_real_distribution<double> distribution(-limit, limit);

  weights.assign(layerOutputSize, std::vector<double>(layerInputSize));
  for (auto &row : weights) {
    for (double &value : row) {
      value = distribution(randomGenerator);
    }
  }

  // Zero-initialized bias
  bias.assign(layerOutputSize, 0.0);
}

void Layer::setParameters(std::vector<std::vector<double>> weights,
                          std::vector<double> bias) {
  this->weights = std::move(weights);
  this->bias = std::move(bias);
}

void Layer::forwardPropagation(const std::vector<double> &previousLayerOutput) {
  this->activationOutput = std::vector<double>(this->layerOutputSize, 0.0);
  this->preActivationOutput = std::vector<double>(this->layerOutputSize, 0.0);

  for (size_t i = 0; i < this->layerOutputSize; i++) {
    auto &preActivation = this->preActivationOutput.at(i);
    auto &activation = this->activationOutput.at(i);
    const auto &weights = this->weights.at(i);
    const auto &prev = previousLayerOutput;
    const auto &bias = this->bias.at(i);

    preActivation = dnn::dotProduct(weights, prev) + bias;

    activation = this->getActivationFunction()->activation(preActivation);
  }
}

void Layer::backwardPropagation(
    const std::vector<double> &dActivationOutput,
    const std::vector<double> &previousLayerOutput) {

  auto dPreActivation = std::vector<double>(this->layerOutputSize);

  for (size_t i = 0; i < this->preActivationOutput.size(); i++) {
    auto &dPreAct = dPreActivation.at(i);
    const auto &dActOut = dActivationOutput.at(i);
    const auto &preActOut = this->preActivationOutput.at(i);

    dPreAct =
        dActOut * this->getActivationFunction()->activationBackwards(preActOut);
  }

  // this->dWeights = std::vector<std::vector<double>>(this->layerOutputSize);
  // for (auto &v : this->dWeights) {
  //   v = std::vector<double>(this->layerOutputSize);
  // }
  this->dWeights = std::vector<std::vector<double>>();
  for (size_t i = 0; i < this->layerOutputSize; i++) {
    this->dWeights.push_back(std::vector<double>(this->layerOutputSize));
  }

  for (size_t j = 0; j < this->layerOutputSize; j++) {
    for (size_t i = 0; i < this->layerOutputSize; i++) {
      auto &dWeight = this->dWeights.at(i).at(j);
      const auto &dPreAct = dPreActivation.at(i);
      const auto &preLayerOut = previousLayerOutput.at(j);

      dWeight = dPreAct * preLayerOut;
    }
  }

  for (size_t j = 0; j < this->layerOutputSize; j++) {
    for (size_t i = 0; i < this->layerOutputSize; i++) {
      auto &accDWeight = this->accumulatedDWeights.at(i).at(j);
      const auto &dWeight = this->dWeights.at(i).at(j);

      accDWeight += dWeight;
    }
    auto &accDBias = this->accumulatedDBias.at(j);
    const auto &dBias = this->dBias.at(j);

    accDBias = dBias;
  }

  this->numProcessedSamples++;

  this->dPreviousLayerOutput = std::vector<double>(this->layerOutputSize, 0.0);

  for (size_t j = 0; j < this->layerOutputSize; j++) {
    auto weightsColumn = std::vector<double>(this->layerOutputSize);

    for (size_t i = 0; i < this->layerOutputSize; i++) {
      // Might be the wrong way around but I don't think so
      weightsColumn.at(i) = this->weights.at(i).at(j);
    }

    auto &dPrevLayOut = this->dPreviousLayerOutput.at(j);
    dPrevLayOut = dnn::dotProduct(weightsColumn, dPreActivation);
  }
}
void Layer::updateParameters(const std::vector<std::vector<double>> &dWeights,
                             const std::vector<double> &dBias,
                             double learningRate) {
  for (size_t j = 0; j < this->layerOutputSize; j++) {
    for (size_t i = 0; i < this->layerOutputSize; i++) {
      auto &weight = this->weights.at(i).at(j);
      const auto &dWeight = dWeights.at(i).at(j);

      weight -= learningRate * dWeight;
    }

    auto &bias = this->bias.at(j);
    const auto &dB = dBias.at(j);

    bias -= learningRate * dB;
  }
}

void Layer::commitToWeights(double learningRate) {
  for (size_t j = 0; j < this->layerOutputSize; j++) {
    for (size_t i = 0; i < this->layerOutputSize; i++) {
      auto &accDWeight = this->accumulatedDWeights.at(i).at(j);

      accDWeight /= numProcessedSamples;
    }

    auto &accDBias = this->accumulatedDBias.at(j);

    accDBias /= numProcessedSamples;
  }

  this->updateParameters(this->dWeights, this->dBias, learningRate);

  for (auto &v : this->accumulatedDWeights) {
    for (auto &v2 : v) {
      v2 = 0.0;
    }
  }

  for (auto &v : this->accumulatedDBias) {
    v = 0.0;
  }

  this->numProcessedSamples = 0;
}

uint64_t Layer::getId() const { return id; }

const std::string &Layer::getName() const { return name; }

const std::vector<double> &Layer::getActivationOutput() const {
  return activationOutput;
}

const std::vector<double> &Layer::getPreActivationOutput() const {
  return preActivationOutput;
}

ActivationFunction *Layer::getActivationFunction() const {
  return activationFunction;
}

const std::vector<std::vector<double>> &Layer::getWeights() const {
  return weights;
}

const std::vector<double> &Layer::getBias() const { return bias; }

const std::vector<double> &Layer::getDPreviousLayerOutput() const {
  return dPreviousLayerOutput;
}

const std::vector<std::vector<double>> &Layer::getDWeights() const {
  return dWeights;
}

const std::vector<double> &Layer::getDBias() const { return dBias; }

// custom
const uint64_t &Layer::getLayerInputSize() const { return layerInputSize; }

const uint64_t &Layer::getLayerOuputSize() const { return layerOutputSize; }

} // namespace dnn
