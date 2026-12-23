"""The simple model that your network must beat. Run it first: python baseline.py"""

from task import load, save_result


def fit_baseline():
    """Fits a simple model from Machine learning 1 on the training part. Gives its name, and a function from inputs to a list of classes."""
    x, y = load("train")
    raise SystemExit("TODO: fit a logistic regression or a boosted tree here.")
    return "logistic regression", lambda inputs: ...


if __name__ == "__main__":
    name, predict = fit_baseline()
    x, y = load("val")
    right = sum(int(a) == int(b) for a, b in zip(predict(x), y))
    save_result("baseline", {"name": name, "val_right": right, "val_total": len(y)})
    print(f"{name}: right {right} of {len(y)} in validation")
