"""
Mini AI Model Trainer Framework
Based on UML class diagram with full OOP relationships:
- Composition: BaseModel owns ModelConfig (1-to-1)
- Inheritance: LinearRegressionModel and NeuralNetworkModel extend BaseModel
- Aggregation: Trainer borrows NeuralNetworkModel (uses-a)
- Association: Trainer borrows DataLoader (1-to-1)
"""

from abc import ABC, abstractmethod
import random


# ─────────────────────────────────────────────
# ModelConfig
# ─────────────────────────────────────────────

class ModelConfig:
    """Holds hyperparameters for any model."""

    def __init__(self, name: str, lr: float = 0.01, epochs: int = 10):
        self.model_name: str = name
        self.learning_rate: float = lr
        self.epochs: int = epochs

    def __repr__(self) -> str:
        return (
            f"ModelConfig(name={self.model_name!r}, "
            f"lr={self.learning_rate}, epochs={self.epochs})"
        )


# ─────────────────────────────────────────────
# BaseModel  (Abstract Base Class)
# ─────────────────────────────────────────────

class BaseModel(ABC):
    """Abstract base class for all models.

    Owns a ModelConfig instance (composition, 1-to-1).
    Tracks total instances via a class variable.
    """

    model_count: int = 0          # class variable

    def __init__(self, config: ModelConfig):
        self.config: ModelConfig = config   # composition
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data: list) -> None:    # must override
        ...

    @abstractmethod
    def evaluate(self, data: list) -> float:  # must override
        ...

    def summary(self) -> str:
        return (
            f"[{self.__class__.__name__}] "
            f"config={self.config!r}"
        )


# ─────────────────────────────────────────────
# LinearRegressionModel  (inherits BaseModel)
# ─────────────────────────────────────────────

class LinearRegressionModel(BaseModel):
    """Simple linear regression: y = weight * x + bias."""

    def __init__(self, lr: float = 0.01, epochs: int = 10):
        config = ModelConfig(name="LinearRegression", lr=lr, epochs=epochs)
        super().__init__(config)          # uses super().__init__(config)
        self.weight: float = 0.0
        self.bias: float = 0.0

    def train(self, data: list) -> None:  # override
        """Gradient descent on (x, y) pairs."""
        lr = self.config.learning_rate
        for epoch in range(self.config.epochs):
            total_loss = 0.0
            for x, y in data:
                pred = self.weight * x + self.bias
                err = pred - y
                self.weight -= lr * 2 * err * x
                self.bias   -= lr * 2 * err
                total_loss  += err ** 2
            if (epoch + 1) % max(1, self.config.epochs // 5) == 0:
                print(f"  Epoch {epoch+1}/{self.config.epochs}  "
                      f"loss={total_loss/len(data):.4f}  "
                      f"w={self.weight:.4f}  b={self.bias:.4f}")

    def evaluate(self, data: list) -> float:  # override
        """Return mean squared error."""
        mse = sum((self.weight * x + self.bias - y) ** 2
                  for x, y in data) / len(data)
        return mse

    def predict(self, x: float) -> float:
        return self.weight * x + self.bias


# ─────────────────────────────────────────────
# NeuralNetworkModel  (inherits BaseModel)
# ─────────────────────────────────────────────

class NeuralNetworkModel(BaseModel):
    """Toy fully-connected neural network (no external deps)."""

    def __init__(self, layers: list[int], lr: float = 0.01, epochs: int = 10):
        config = ModelConfig(name="NeuralNetwork", lr=lr, epochs=epochs)
        super().__init__(config)          # uses super().__init__(config)
        self.layers: list[int] = layers

        # Initialise weights as (layer_sizes) list of 2-D weight matrices
        self._weights: list[list[list[float]]] = []
        for i in range(len(layers) - 1):
            fan_in, fan_out = layers[i], layers[i + 1]
            w = [[random.gauss(0, 0.1) for _ in range(fan_out)]
                 for _ in range(fan_in)]
            self._weights.append(w)

    # -- tiny helpers -------------------------------------------------

    @staticmethod
    def _relu(x: float) -> float:
        return max(0.0, x)

    @staticmethod
    def _matmul_vec(W: list[list[float]], v: list[float]) -> list[float]:
        """W: (fan_in × fan_out), v: (fan_in,) → out: (fan_out,)"""
        fan_out = len(W[0])
        out = [0.0] * fan_out
        for j in range(fan_out):
            out[j] = sum(W[i][j] * v[i] for i in range(len(v)))
        return out

    def _forward(self, x: list[float]) -> list[float]:
        activation = x
        for W in self._weights:
            activation = [self._relu(z) for z in self._matmul_vec(W, activation)]
        return activation

    # -- abstract implementations ------------------------------------

    def train(self, data: list) -> None:  # override
        """Simulated training loop (forward pass only; loss logged)."""
        for epoch in range(self.config.epochs):
            loss = 0.0
            for x, y_true in data:
                out = self._forward(x if isinstance(x, list) else [x])
                # scalar target: use first output neuron
                pred = out[0] if out else 0.0
                loss += (pred - (y_true[0] if isinstance(y_true, list) else y_true)) ** 2
            if (epoch + 1) % max(1, self.config.epochs // 5) == 0:
                print(f"  Epoch {epoch+1}/{self.config.epochs}  "
                      f"loss={loss/len(data):.4f}  "
                      f"arch={self.layers}")

    def evaluate(self, data: list) -> float:  # override
        """Return mean squared error using forward pass."""
        total = 0.0
        for x, y_true in data:
            out = self._forward(x if isinstance(x, list) else [x])
            pred = out[0] if out else 0.0
            y = y_true[0] if isinstance(y_true, list) else y_true
            total += (pred - y) ** 2
        return total / len(data)


# ─────────────────────────────────────────────
# DataLoader
# ─────────────────────────────────────────────

class DataLoader:
    """Wraps a dataset and exposes it via get_data()."""

    def __init__(self, dataset: list[float]):
        self.dataset: list[float] = dataset

    def get_data(self) -> list:
        return self.dataset


# ─────────────────────────────────────────────
# Trainer  (aggregates BaseModel + borrows DataLoader)
# ─────────────────────────────────────────────

class Trainer:
    """Orchestrates training and evaluation.

    Aggregation (uses-a): holds a reference to a BaseModel.
    Association (borrows): holds a reference to a DataLoader.
    run() demonstrates polymorphism — works for *any* BaseModel subclass.
    """

    def __init__(self, model: BaseModel, loader: DataLoader):
        self.model: BaseModel = model     # aggregation
        self.loader: DataLoader = loader  # association / borrow

    def run(self) -> None:                # polymorphism
        data = self.loader.get_data()
        print(f"\n{'='*55}")
        print(f"  Training  →  {self.model.summary()}")
        print(f"{'='*55}")
        self.model.train(data)
        mse = self.model.evaluate(data)
        print(f"\n  ✓ Final MSE: {mse:.6f}")
        print(f"  Total models instantiated: {BaseModel.model_count}")


# ─────────────────────────────────────────────
# Demo / entry-point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(42)

    # ── Dataset: y = 2x + 1  (with tiny noise) ──────────────────────
    lin_data = [(x * 0.1, 2 * x * 0.1 + 1 + random.gauss(0, 0.05))
                for x in range(-50, 51)]

    # ── 1. Linear Regression ─────────────────────────────────────────
    print("\n>>> LinearRegressionModel")
    lr_model  = LinearRegressionModel(lr=0.005, epochs=20)
    lr_loader = DataLoader(lin_data)
    Trainer(lr_model, lr_loader).run()
    print(f"  predict(5.0) = {lr_model.predict(5.0):.4f}  (expected ≈ 11.0)")

    # ── 2. Neural Network ────────────────────────────────────────────
    print("\n>>> NeuralNetworkModel")
    nn_model  = NeuralNetworkModel(layers=[1, 8, 4, 1], lr=0.01, epochs=20)
    nn_loader = DataLoader(lin_data)
    Trainer(nn_model, nn_loader).run()

    # ── class-level counter ──────────────────────────────────────────
    print(f"\n  BaseModel.model_count = {BaseModel.model_count}  (LinearRegression + NeuralNetwork)")